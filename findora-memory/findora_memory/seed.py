"""Demo data: three days of realistic memories built from real photos + real model detections.

    python -m findora_memory seed            (add demo data)
    python -m findora_memory seed --reset    (wipe the user's memories first)

Lets the frontend (Vinutha) and the backend (Kavya) build and test screens
before the camera is connected.
"""

from __future__ import annotations

import io
import json
from datetime import timedelta
from pathlib import Path

from PIL import Image

from .contracts import DetectionEvent, LocationInfo
from .service import MemoryService
from .timeutil import utcnow

DEMO = Path(__file__).resolve().parent / "demo"

# (minutes ago, item, event, camera_id, camera_name, anchor, relation, region, demo photo)
SCENARIO = [
    (2 * 1440 + 600, "keys", "picked_up", "cam-bedroom", "Bedroom", None, None, "center", "hand_holding_keys.jpg"),
    (2 * 1440 + 590, "keys", "put_down", "cam-living", "Living Room", "table", "on", "middle right", "keys_on_table.jpg"),
    (1440 + 700, "keys", "picked_up", "cam-living", "Living Room", None, None, "center", "hand_holding_keys.jpg"),
    (1440 + 698, "keys", "carried_away", "cam-living", "Living Room", None, None, "center", "hand_holding_keys.jpg"),
    (1440 + 300, "wallet", "put_down", "cam-bedroom", "Bedroom", "desk", "on", "center", "hand_with_wallet.jpg"),
    (1440 + 120, "keys", "put_down", "cam-living", "Living Room", "table", "on", "middle right", "keys_on_table.jpg"),
    (1440 + 60, "wallet", "seen", "cam-bedroom", "Bedroom", "desk", "on", "center", "hand_with_wallet.jpg"),
    (300, "phone", "picked_up", "cam-living", "Living Room", None, None, "center", "hand_holding_phone.jpg"),
    (240, "phone", "put_down", "cam-living", "Living Room", "sofa", "on", "center", "hand_holding_phone.jpg"),
    (180, "wallet", "picked_up", "cam-bedroom", "Bedroom", "desk", "on", "center", "hand_with_wallet.jpg"),
    (178, "wallet", "carried_away", "cam-bedroom", "Bedroom", None, None, "center", "hand_with_wallet.jpg"),
    (95, "keys", "picked_up", "cam-bedroom", "Bedroom", None, None, "center", "hand_holding_keys.jpg"),
    (38, "keys", "put_down", "cam-living", "Living Room", "table", "on", "middle right", "keys_on_table.jpg"),
    (37, "keys", "seen", "cam-living", "Living Room", "table", "on", "middle right", "keys_on_table.jpg"),
    (36, "keys", "seen", "cam-living", "Living Room", "table", "on", "middle right", "keys_on_table.jpg"),
    (10, "phone", "seen", "cam-living", "Living Room", "sofa", "on", "center", "hand_holding_phone.jpg"),
]


def _crop(img: Image.Image, box: list[float], grow: float = 1.8) -> bytes:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1, 96) * grow / 2
    c = img.crop((int(max(0, cx - half)), int(max(0, cy - half)), int(min(img.width, cx + half)), int(min(img.height, cy + half))))
    buf = io.BytesIO()
    c.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def seed_demo(service: MemoryService, user_id: str = "default", reset: bool = False) -> dict:
    meta = {m["file"]: m for m in json.loads((DEMO / "demo.json").read_text(encoding="utf-8"))}
    if reset:
        for label in service.known_labels(user_id):
            service.forget_item(user_id, label)
    now = utcnow()
    counts = {"created": 0, "merged": 0, "duplicate": 0}
    for minutes, label, kind, cam_id, cam_name, anchor, relation, region, photo in sorted(SCENARIO, key=lambda r: -r[0]):
        m = meta[photo]
        raw = (DEMO / photo).read_bytes()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        desc = f"{relation} the {anchor}" if anchor else f"{region} of the view"
        ev = DetectionEvent(
            event_id=f"demo-{user_id}-{label}-{kind}-{minutes}",
            event_type=kind,
            label=label,
            confidence=float(m["confidence"]) if m["label"] == label else 0.6,
            bbox=m["bbox"],
            frame_width=m["width"],
            frame_height=m["height"],
            near_hand=kind in ("picked_up", "carried_away"),
            camera_id=cam_id,
            camera_name=cam_name,
            location=LocationInfo(anchor=anchor, relation=relation, region=region, description=desc),
            timestamp=now - timedelta(minutes=minutes),
            user_id=user_id,
            source="findora-demo",
        )
        res = service.ingest(ev, snapshot=raw, crop=_crop(img, m["bbox"]))
        counts[res["status"]] += 1
    return counts
