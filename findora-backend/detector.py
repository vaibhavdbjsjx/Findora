"""Detection helper used by the /detect endpoint.

Delegates to the verified Findora Vision pipeline (YOLOE-26 ONNX + MediaPipe
Hand Landmarker) instead of falling back to generic yolov8n.pt weights or
filtering to only "cell phone".
"""
from __future__ import annotations

import threading
from typing import Optional

from findora_vision.api import VisionService, decode_image
from findora_vision.config import VisionConfig

_LOCK = threading.Lock()
_SERVICE: Optional[VisionService] = None


def use_vision_service(service: VisionService) -> None:
    """Reuse an already-loaded VisionService (avoids loading the ONNX model twice)."""
    global _SERVICE
    with _LOCK:
        _SERVICE = service


def _get_service() -> VisionService:
    global _SERVICE
    with _LOCK:
        if _SERVICE is None:
            cfg = VisionConfig.load()
            cfg.memory.enabled = False
            _SERVICE = VisionService(cfg)
            targets = ", ".join(f"{c.index}:{c.label}" for c in _SERVICE.detector.classes if c.kind == "target")
            print(
                f"[detector] loaded {_SERVICE.detector.model_path.resolve()} "
                f"(providers={_SERVICE.detector.providers}, targets=[{targets}])"
            )
        return _SERVICE


def detect(image_bytes: bytes, hand_only: bool = True) -> tuple[list[dict], int, int]:
    """Return (detections, width, height) where each item is {name, conf, box}."""
    frame = decode_image(image_bytes)
    h, w = frame.shape[:2]
    svc = _get_service()
    with svc._image_lock:
        res = svc.image_pipeline().detect_image(frame, emit=False, hand_only=hand_only)

    out = [
        {
            "name": item.label,
            "conf": round(float(item.confidence), 2),
            "box": [round(float(v), 1) for v in item.bbox],
        }
        for item in res.items
        if item.relevant
    ]
    return out, w, h
