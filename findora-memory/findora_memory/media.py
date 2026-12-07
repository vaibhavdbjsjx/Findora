"""Image storage for memories: validated JPEGs, thumbnails, optional encryption at rest."""

from __future__ import annotations

import io
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 12 * 1024 * 1024


class MediaError(ValueError):
    pass


class MediaStore:
    def __init__(self, root: Path, encrypt: bool = False, key: Optional[str] = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._fernet = None
        if encrypt:
            from cryptography.fernet import Fernet

            if not key:
                key_file = self.root.parent / "media.key"
                if key_file.exists():
                    key = key_file.read_text().strip()
                else:
                    key = Fernet.generate_key().decode()
                    key_file.write_text(key)
                    try:
                        os.chmod(key_file, 0o600)
                    except OSError:  # pragma: no cover - Windows
                        pass
            self._fernet = Fernet(key.encode() if isinstance(key, str) else key)

    @property
    def encrypted(self) -> bool:
        return self._fernet is not None

    # ------------------------------------------------------------------
    @staticmethod
    def _normalise(data: bytes, max_side: Optional[int] = None, quality: int = 88) -> tuple[bytes, tuple[int, int]]:
        """Validate the bytes are a real image and re-encode as a clean JPEG (strips EXIF/GPS metadata)."""
        if not data:
            raise MediaError("empty image")
        if len(data) > MAX_IMAGE_BYTES:
            raise MediaError("image too large")
        try:
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as exc:
            raise MediaError(f"invalid image: {exc}") from exc
        if max_side and max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality, optimize=True)
        return out.getvalue(), img.size

    def _write(self, data: bytes, kind: str, when: datetime) -> str:
        rel = Path(when.strftime("%Y/%m/%d")) / f"{uuid.uuid4().hex}_{kind}.jpg"
        if self._fernet is not None:
            data = self._fernet.encrypt(data)
            rel = rel.with_name(rel.name + ".enc")
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)  # atomic: a crash never leaves half-written images
        return rel.as_posix()

    def save_image(self, data: bytes, kind: str, when: datetime, max_side: int = 1280) -> str:
        jpeg, _ = self._normalise(data, max_side)
        return self._write(jpeg, kind, when)

    def save_thumbnail(self, data: bytes, when: datetime, size: int = 320) -> str:
        jpeg, _ = self._normalise(data, size, quality=82)
        return self._write(jpeg, "thumb", when)

    # ------------------------------------------------------------------
    def resolve(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if self.root.resolve() not in path.parents:
            raise MediaError("invalid media path")
        return path

    def load(self, rel: str) -> bytes:
        path = self.resolve(rel)
        if not path.exists():
            raise FileNotFoundError(rel)
        data = path.read_bytes()
        if path.name.endswith(".enc"):
            if self._fernet is None:
                raise MediaError("image is encrypted but no key is configured")
            data = self._fernet.decrypt(data)
        return data

    def delete(self, rel: Optional[str]) -> None:
        if not rel:
            return
        try:
            self.resolve(rel).unlink(missing_ok=True)
        except (MediaError, OSError):
            pass

    def usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
