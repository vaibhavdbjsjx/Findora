"""Settings for Findora Memory — read from environment variables or a `.env` file.

    FINDORA_DB_URL            sqlite:///data/findora_memory.db   (PostgreSQL/MySQL URLs work too)
    FINDORA_MEDIA_DIR         data/media
    FINDORA_ENCRYPT_MEDIA     false   -> true encrypts every stored image (AES via Fernet)
    FINDORA_MEDIA_KEY         (optional) base64 Fernet key; auto-generated into data/media.key if missing
    FINDORA_API_KEY           (optional) if set, write endpoints need header  X-API-Key: <key>
    FINDORA_MERGE_WINDOW_S    120     -> repeated sightings at the same place within this window are merged
    FINDORA_RETENTION_DAYS    30      -> images older than this are deleted by the cleanup job
    FINDORA_KEEP_MIN_PER_ITEM 5       -> ...but the newest N images per item are always kept
    FINDORA_TIMEZONE          (optional) e.g. Asia/Kolkata — defaults to this computer's time zone
    FINDORA_HOST / FINDORA_PORT   0.0.0.0 / 8001
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _bool(v: Optional[str], default: bool = False) -> bool:
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class Settings:
    db_url: str = "sqlite:///data/findora_memory.db"
    media_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "media")
    encrypt_media: bool = False
    media_key: Optional[str] = None
    api_key: Optional[str] = None
    merge_window_s: float = 120.0
    retention_days: int = 30
    keep_min_per_item: int = 5
    timezone: Optional[str] = None
    host: str = "0.0.0.0"
    port: int = 8001
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    url_prefix: str = "/memory"

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> "Settings":
        _load_dotenv(env_file or PROJECT_ROOT / ".env")
        e = os.environ
        db_url = e.get("FINDORA_DB_URL", "sqlite:///data/findora_memory.db")
        if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////") and ":memory:" not in db_url:
            rel = db_url[len("sqlite:///") :]
            if not Path(rel).is_absolute():
                db_url = "sqlite:///" + str(_resolve(rel))
        return cls(
            db_url=db_url,
            media_dir=_resolve(e.get("FINDORA_MEDIA_DIR", "data/media")),
            encrypt_media=_bool(e.get("FINDORA_ENCRYPT_MEDIA"), False),
            media_key=e.get("FINDORA_MEDIA_KEY") or None,
            api_key=e.get("FINDORA_API_KEY") or None,
            merge_window_s=float(e.get("FINDORA_MERGE_WINDOW_S", 120)),
            retention_days=int(e.get("FINDORA_RETENTION_DAYS", 30)),
            keep_min_per_item=int(e.get("FINDORA_KEEP_MIN_PER_ITEM", 5)),
            timezone=e.get("FINDORA_TIMEZONE") or None,
            host=e.get("FINDORA_HOST", "0.0.0.0"),
            port=int(e.get("FINDORA_PORT", 8001)),
            cors_origins=[o.strip() for o in e.get("FINDORA_CORS_ORIGINS", "*").split(",") if o.strip()],
        )
