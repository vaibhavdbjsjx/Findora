"""Privacy filter: faces are blurred before any image leaves the vision engine."""

from __future__ import annotations

import base64
import logging
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from .geometry import expand

log = logging.getLogger("findora.privacy")

_haar = None
_haar_tried = False


def _haar_faces(frame: np.ndarray) -> list[list[float]]:
    """Fallback face detector (OpenCV Haar cascade) when the model has no 'face' class."""
    global _haar, _haar_tried
    if not _haar_tried:
        _haar_tried = True
        try:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
            c = cv2.CascadeClassifier(path)
            _haar = None if c.empty() else c
        except Exception:  # pragma: no cover - depends on the OpenCV build
            _haar = None
    if _haar is None:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(30, 30))
    return [[float(x), float(y), float(x + w), float(y + h)] for (x, y, w, h) in faces]


def blur_boxes(frame: np.ndarray, boxes: Iterable[Sequence[float]], grow: float = 1.25) -> np.ndarray:
    """Return a copy of the frame with strong pixelation + blur inside each box."""
    out = frame.copy()
    h, w = out.shape[:2]
    for b in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in expand(b, grow, w, h)]
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        roi = out[y1:y2, x1:x2]
        small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)), interpolation=cv2.INTER_LINEAR)
        pix = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(pix, (0, 0), sigmaX=max(2.0, (x2 - x1) / 30))
    return out


def privacy_filter(frame: np.ndarray, face_boxes: list[list[float]], enabled: bool, model_has_faces: bool) -> np.ndarray:
    if not enabled:
        return frame
    boxes = list(face_boxes)
    if not model_has_faces:
        boxes += _haar_faces(frame)
    return blur_boxes(frame, boxes) if boxes else frame


def encode_jpeg(img: np.ndarray, quality: int = 85, max_width: Optional[int] = None) -> bytes:
    if max_width and img.shape[1] > max_width:
        s = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_jpeg_b64(img: np.ndarray, quality: int = 85, max_width: Optional[int] = None) -> str:
    return base64.b64encode(encode_jpeg(img, quality, max_width)).decode("ascii")


def crop_with_context(frame: np.ndarray, box: Sequence[float], grow: float = 1.8, min_size: int = 96) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = expand(box, grow, w, h)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1, min_size) / 2  # square crop looks better in cards
    x1, x2 = int(max(0, cx - half)), int(min(w, cx + half))
    y1, y2 = int(max(0, cy - half)), int(min(h, cy + half))
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size else frame
