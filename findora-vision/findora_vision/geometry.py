"""Small, dependency-free geometry helpers (boxes are [x1, y1, x2, y2] floats)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

Box = Sequence[float]


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)[:, None, :]
    b = np.asarray(b, dtype=np.float32)[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def center(b: Box) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def expand(b: Box, scale: float, width: int | None = None, height: int | None = None) -> list[float]:
    """Grow a box around its centre by `scale` (1.0 = unchanged), optionally clipped to the frame."""
    cx, cy = center(b)
    hw = (b[2] - b[0]) * scale / 2.0
    hh = (b[3] - b[1]) * scale / 2.0
    out = [cx - hw, cy - hh, cx + hw, cy + hh]
    if width is not None and height is not None:
        out = clip(out, width, height)
    return out


def clip(b: Box, width: int, height: int) -> list[float]:
    return [
        float(min(max(b[0], 0), width)),
        float(min(max(b[1], 0), height)),
        float(min(max(b[2], 0), width)),
        float(min(max(b[3], 0), height)),
    ]


def contains_point(b: Box, x: float, y: float) -> bool:
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def point_box_distance(x: float, y: float, b: Box) -> float:
    dx = max(b[0] - x, 0.0, x - b[2])
    dy = max(b[1] - y, 0.0, y - b[3])
    return float((dx * dx + dy * dy) ** 0.5)


def diag(width: int, height: int) -> float:
    return float((width * width + height * height) ** 0.5)


def region_name(b: Box, width: int, height: int) -> str:
    """3x3 grid name of the box centre, e.g. 'top left', 'center', 'bottom right'."""
    cx, cy = center(b)
    col = "left" if cx < width / 3 else ("right" if cx > 2 * width / 3 else "")
    row = "top" if cy < height / 3 else ("bottom" if cy > 2 * height / 3 else "")
    if not row and not col:
        return "center"
    if not row:
        return f"middle {col}"
    if not col:
        return f"{row} center"
    return f"{row} {col}"
