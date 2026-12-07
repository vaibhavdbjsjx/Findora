"""Hand detection.

Primary backend: Google MediaPipe Hand Landmarker (21 landmarks per hand,
handedness, runs in real time on CPU). It gives us fingertips, which makes the
"is this object in the hand?" decision far more precise than a plain box.

Fallback backend: the "hand" class of our own YOLOE detector (box only). It is
used automatically when MediaPipe is not installed / not supported on the
Python version, and it is also merged with MediaPipe results to catch hands
that MediaPipe misses while they are gripping something.
"""

from __future__ import annotations

import atexit
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .geometry import iou

log = logging.getLogger("findora.hands")

FINGERTIPS = (4, 8, 12, 16, 20)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class Hand:
    box: list[float]
    score: float
    handedness: str = ""
    landmarks: Optional[np.ndarray] = None  # (21, 2) pixel coordinates
    source: str = "mediapipe"

    @property
    def size(self) -> float:
        return float(max(self.box[2] - self.box[0], self.box[3] - self.box[1], 1.0))

    def fingertips(self) -> np.ndarray:
        if self.landmarks is None:
            return np.zeros((0, 2), dtype=np.float32)
        return self.landmarks[list(FINGERTIPS)]

    def to_dict(self) -> dict:
        d = {
            "bbox": [round(float(v), 1) for v in self.box],
            "score": round(float(self.score), 3),
            "handedness": self.handedness,
            "source": self.source,
        }
        if self.landmarks is not None:
            d["landmarks"] = [[round(float(x), 1), round(float(y), 1)] for x, y in self.landmarks]
        return d


_OPEN: set = set()  # strong refs: MediaPipe must be closed explicitly, never by the garbage collector


@atexit.register
def _close_all() -> None:
    for h in list(_OPEN):
        h.close()


class MediaPipeHands:
    """Wrapper around the MediaPipe Tasks HandLandmarker."""

    def __init__(self, model_path: str | Path, max_hands: int = 2, min_confidence: float = 0.5, video_mode: bool = True):
        # Silence MediaPipe / LiteRT start-up chatter before the import.
        os.environ.setdefault("GLOG_minloglevel", "2")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"hand model not found: {model_path}")
        self._mp = mp
        self.video_mode = video_mode
        base = mp_python.BaseOptions(model_asset_path=str(model_path))
        mode = mp_vision.RunningMode.VIDEO if video_mode else mp_vision.RunningMode.IMAGE
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=mode,
            num_hands=max_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
        self._last_ts = -1
        self._closed = False
        _OPEN.add(self)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: Optional[float] = None) -> list[Hand]:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.video_mode:
            ts = int(timestamp_ms if timestamp_ms is not None else self._last_ts + 33)
            if ts <= self._last_ts:  # MediaPipe requires strictly increasing timestamps
                ts = self._last_ts + 1
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        hands: list[Hand] = []
        for i, lms in enumerate(result.hand_landmarks or []):
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            pad = 0.12 * max(x2 - x1, y2 - y1)
            box = [max(0.0, x1 - pad), max(0.0, y1 - pad), min(float(w), x2 + pad), min(float(h), y2 + pad)]
            handed, score = "", 1.0
            if result.handedness and i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                handed, score = cat.category_name, float(cat.score)
            hands.append(Hand(box=[float(v) for v in box], score=score, handedness=handed, landmarks=pts, source="mediapipe"))
        return hands

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        _OPEN.discard(self)
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover
            pass


def build_hand_tracker(backend: str, model_path: Path, max_hands: int, min_confidence: float, video_mode: bool = True):
    """Return (tracker | None, backend_name). Never raises — falls back to the detector."""
    if backend in ("none", "detector"):
        return None, backend
    try:
        tracker = MediaPipeHands(model_path, max_hands=max_hands, min_confidence=min_confidence, video_mode=video_mode)
        return tracker, "mediapipe"
    except Exception as exc:  # ImportError, missing model, unsupported platform...
        if backend == "mediapipe":
            log.warning("MediaPipe hands unavailable (%s) — using the detector's 'hand' class instead", exc)
        else:
            log.info("MediaPipe hands unavailable (%s) — using the detector's 'hand' class", exc)
        return None, "detector"


def merge_hands(primary: list[Hand], detector_hands: list[Hand], iou_threshold: float = 0.3) -> list[Hand]:
    """Keep all landmark hands and add detector hands that do not overlap them."""
    merged = list(primary)
    for dh in detector_hands:
        if all(iou(dh.box, ph.box) < iou_threshold for ph in primary):
            merged.append(dh)
    return merged
