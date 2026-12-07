import base64
import io
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from findora_memory.config import Settings  # noqa: E402
from findora_memory.contracts import DetectionEvent, LocationInfo  # noqa: E402
from findora_memory.service import MemoryService  # noqa: E402

NOW = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)  # a Friday, 6 PM (tests use UTC as local time)


def jpeg(w: int = 160, h: int = 120, color=(200, 120, 40), exif: bool = False) -> bytes:
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    if exif:
        ex = Image.Exif()
        ex[0x010F] = "SecretCam"  # Make
        img.save(buf, format="JPEG", exif=ex.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def event(label="keys", kind="put_down", minutes_ago=0.0, anchor="table", camera_id="cam-1", camera_name="Living Room", conf=0.8, user="default", images=True, now=NOW, **kw) -> DetectionEvent:
    loc = LocationInfo(anchor=anchor, relation="on" if anchor else None, region="center", description=f"on the {anchor}" if anchor else "center of the view")
    data = dict(
        event_type=kind,
        label=label,
        confidence=conf,
        bbox=[10, 10, 60, 50],
        frame_width=160,
        frame_height=120,
        camera_id=camera_id,
        camera_name=camera_name,
        location=loc,
        timestamp=now - timedelta(minutes=minutes_ago),
        user_id=user,
    )
    if images:
        data["snapshot_jpeg_b64"] = b64(jpeg())
        data["crop_jpeg_b64"] = b64(jpeg(64, 64, (30, 200, 90)))
    data.update(kw)
    return DetectionEvent(**data)


@pytest.fixture()
def settings(tmp_path):
    return Settings(db_url=f"sqlite:///{tmp_path / 'test.db'}", media_dir=tmp_path / "media", timezone="UTC", merge_window_s=120)


@pytest.fixture()
def svc(settings):
    s = MemoryService(settings)
    yield s
    s.db.dispose()


@pytest.fixture()
def client(svc):
    from fastapi.testclient import TestClient

    from findora_memory.api import create_app

    with TestClient(create_app(svc)) as c:
        yield c
