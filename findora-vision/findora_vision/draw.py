"""Premium-looking live overlay drawn with OpenCV.

Corner-bracket boxes, translucent label pills with status chips, a glowing hand
skeleton, furniture outlines, a glass HUD panel and fading event toasts.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Iterable, Optional

import cv2
import numpy as np

from .hands import HAND_CONNECTIONS, FINGERTIPS


def _bgr(hex_rgb: str) -> tuple[int, int, int]:
    h = hex_rgb.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


# Claude-style palette: warm ivory + burnt orange, with harmonised item colours.
ITEM_COLORS = {
    "keys": _bgr("#D97757"),
    "wallet": _bgr("#6A9BCC"),
    "phone": _bgr("#788C5D"),
    "glasses": _bgr("#CC7AA6"),
    "remote": _bgr("#3E9E8F"),
    "earbuds": _bgr("#9B7BD4"),
    "watch": _bgr("#C9A227"),
    "bag": _bgr("#A0522D"),
    "bottle": _bgr("#3E9E8F"),
}
DEFAULT_ITEM = _bgr("#D97757")
ACCENT = _bgr("#D97757")
ACCENT_STRONG = _bgr("#C15F3C")
HAND_COLOR = ACCENT
ANCHOR_COLOR = _bgr("#E8E6DC")
WHITE = (255, 255, 255)
IVORY = _bgr("#FAF9F5")
INK = _bgr("#141413")
MUTED = _bgr("#6B6A63")
STATUS_STYLE = {
    "in_hand": ("IN HAND", ACCENT_STRONG),
    "placed": ("PLACED", _bgr("#4C8C5B")),
    "seen": ("SEEN", _bgr("#5B7FB8")),
    "idle": ("", _bgr("#8A887F")),
    "new": ("", _bgr("#8A887F")),
}
EVENT_TEXT = {
    "picked_up": "picked up",
    "put_down": "put down",
    "carried_away": "carried away",
    "seen": "seen",
}
FONT = cv2.FONT_HERSHEY_DUPLEX
AA = cv2.LINE_AA


def item_color(label: str) -> tuple[int, int, int]:
    return ITEM_COLORS.get(label, DEFAULT_ITEM)


def _scale(img: np.ndarray) -> float:
    return float(np.clip(img.shape[1] / 1280.0, 0.5, 2.0))


def _blend(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, alpha: float) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def _rounded(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, r: int, color, alpha: float = 1.0) -> None:
    """Filled rounded rectangle with optional transparency."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    roi = img[y1 : y2 + 1, x1 : x2 + 1]
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    rw, rh = x2 - x1, y2 - y1
    cv2.rectangle(mask, (r, 0), (rw - r, rh), 255, -1)
    cv2.rectangle(mask, (0, r), (rw, rh - r), 255, -1)
    for cx, cy in ((r, r), (rw - r, r), (r, rh - r), (rw - r, rh - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1, AA)
    color_img = np.empty_like(roi)
    color_img[:] = color
    m = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
    roi[:] = (color_img * m + roi * (1 - m)).astype(np.uint8)


def _text(img, text: str, org, scale: float, color, thickness: int = 1) -> None:
    cv2.putText(img, text, org, FONT, scale, color, thickness, AA)


def _pill(img, x: int, y: int, text: str, bg, fg=WHITE, scale: float = 0.5, alpha: float = 0.88, pad: int = 7) -> tuple[int, int]:
    """Draw a pill whose top-left is (x, y). Returns (width, height)."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    w_, h_ = tw + 2 * pad, th + base + pad
    _rounded(img, x, y, x + w_, y + h_, h_ // 2, bg, alpha)
    _text(img, text, (x + pad, y + h_ - pad // 2 - base + 1), scale, fg, 1)
    return w_, h_


def _brackets(img, box, color, thickness: int, alpha_fill: float = 0.10) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    _blend(img, x1, y1, x2, y2, color, alpha_fill)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, AA)
    L = int(np.clip(0.25 * min(x2 - x1, y2 - y1), 8, 42))
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), color, thickness + 1, AA)
        cv2.line(img, (px, py), (px, py + dy * L), color, thickness + 1, AA)


def _dashed_rect(img, box, color, dash: int = 8) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        length = int(max(abs(bx - ax), abs(by - ay)))
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            t0, t1 = s / max(length, 1), e / max(length, 1)
            p0 = (int(ax + (bx - ax) * t0), int(ay + (by - ay) * t0))
            p1 = (int(ax + (bx - ax) * t1), int(ay + (by - ay) * t1))
            cv2.line(img, p0, p1, color, 1, AA)


def draw_hands(img, hands, s: float) -> None:
    glow = img.copy()
    for h in hands:
        if h.landmarks is not None:
            pts = h.landmarks.astype(int)
            for a, b in HAND_CONNECTIONS:
                cv2.line(glow, tuple(pts[a]), tuple(pts[b]), HAND_COLOR, max(4, int(7 * s)), AA)
        else:
            _dashed_rect(img, h.box, HAND_COLOR, dash=10)
    cv2.addWeighted(glow, 0.35, img, 0.65, 0, dst=img)
    for h in hands:
        if h.landmarks is None:
            continue
        pts = h.landmarks.astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), WHITE, max(1, int(1.6 * s)), AA)
        for i, p in enumerate(pts):
            r = max(2, int((4.5 if i in FINGERTIPS else 2.8) * s))
            cv2.circle(img, tuple(p), r + 1, HAND_COLOR, -1, AA)
            cv2.circle(img, tuple(p), r - 1, WHITE, -1, AA)
        if h.handedness:
            x, y = int(h.box[0]), max(0, int(h.box[1]) - int(26 * s))
            _pill(img, x, y, f"{h.handedness} hand", HAND_COLOR, WHITE, 0.42 * s, 0.9)


def draw_items(img, items, s: float, show_idle: bool = True) -> None:
    for it in sorted(items, key=lambda i: i.relevant):
        color = item_color(it.label)
        if not it.relevant:
            if show_idle:
                _dashed_rect(img, it.bbox, tuple(int(c * 0.6) for c in color), dash=6)
                _pill(img, int(it.bbox[0]), max(0, int(it.bbox[1]) - int(22 * s)), it.display.lower(), (40, 40, 40), (200, 200, 200), 0.38 * s, 0.6, 5)
            continue
        thick = max(2, int(2.2 * s)) if it.status == "in_hand" else max(1, int(1.6 * s))
        _brackets(img, it.bbox, color, thick, 0.06 if it.status == "in_hand" else 0.03)
        tag = f"{it.display}  {int(round(it.confidence * 100))}%"
        if it.track_id is not None:
            tag += f"  #{it.track_id}"
        x, y = int(it.bbox[0]), int(it.bbox[1])
        (tw, th), _ = cv2.getTextSize(tag, FONT, 0.52 * s, 1)
        py = y - int(30 * s) if y - int(30 * s) > 0 else int(it.bbox[3]) + int(6 * s)
        w_, h_ = _pill(img, x, py, tag, color, WHITE, 0.52 * s, 0.94)
        label, scolor = STATUS_STYLE.get(it.status, ("", None))
        if label:
            _pill(img, x + w_ + int(6 * s), py, label, scolor, WHITE, 0.42 * s, 0.94)


def draw_zones(img, zones, s: float) -> None:
    for name, box, _rel in zones:
        _dashed_rect(img, box, ACCENT, dash=10)
        _pill(img, int(box[0]) + 4, int(box[1]) + 4, name, ACCENT, WHITE, 0.42 * s, 0.85, 5)


def draw_anchors(img, anchors, s: float) -> None:
    for a in anchors:
        _dashed_rect(img, a.box, ANCHOR_COLOR, dash=12)
        _pill(img, int(a.box[0]) + 4, int(a.box[1]) + 4, a.display or a.label, IVORY, INK, 0.4 * s, 0.8, 5)


def draw_hud(img, info: dict, s: float) -> None:
    pad = int(14 * s)
    extras = []
    if info.get("my_items"):
        extras.append(f"my items: {info['my_items']}")
    if info.get("low_light"):
        extras.append("low-light boost")
    if info.get("wearable"):
        extras.append("wearable")
    lines = [
        info.get("camera_name", "Camera") + ("  |  " + "  |  ".join(extras) if extras else ""),
        f"{info.get('fps', 0):.1f} fps  |  {info.get('inference_ms', 0):.0f} ms  |  {info.get('model', '')}",
        f"hands: {info.get('hand_backend', '-')}  |  memory: {info.get('memory', '-')}",
    ]
    w_ = int(max(cv2.getTextSize(t, FONT, 0.46 * s, 1)[0][0] for t in lines + ["FINDORA AI    LIVE"]) + 2 * pad + 10 * s)
    h_ = int(pad * 2 + 30 * s + 22 * s * len(lines))
    _rounded(img, pad, pad, pad + w_, pad + h_, int(14 * s), IVORY, 0.9)
    x, y = 2 * pad, pad + int(30 * s)
    _text(img, "FINDORA", (x, y), 0.72 * s, INK, max(1, int(1.5 * s)))
    fw = cv2.getTextSize("FINDORA", FONT, 0.72 * s, max(1, int(1.5 * s)))[0][0]
    _text(img, " AI", (x + fw, y), 0.72 * s, ACCENT_STRONG, max(1, int(1.5 * s)))
    blink = int(time.time() * 2) % 2 == 0
    lx = x + fw + int(60 * s)
    cv2.circle(img, (lx, y - int(7 * s)), max(3, int(5 * s)), ACCENT if blink else _bgr("#F0C4B4"), -1, AA)
    _text(img, "LIVE", (lx + int(10 * s), y - int(1 * s)), 0.42 * s, MUTED, 1)
    for i, t in enumerate(lines):
        _text(img, t, (x, y + int(24 * s) * (i + 1)), 0.46 * s, MUTED if i else INK, 1)
    mode = "HAND FOCUS" if info.get("hand_only", True) else "FULL SCENE"
    _pill(img, pad, pad + h_ + int(8 * s), mode, ACCENT if info.get("hand_only", True) else INK, WHITE, 0.42 * s, 0.94)


def draw_toasts(img, recent: Iterable[dict], s: float, ttl: float = 8.0) -> None:
    now = time.time()
    h, w = img.shape[:2]
    y = h - int(16 * s)
    shown = 0
    for ev in recent:
        try:
            t = datetime.fromisoformat(ev["timestamp"]).timestamp()
        except Exception:
            continue
        age = now - t
        if age > ttl or shown >= 3:
            continue
        alpha = 0.9 if age < ttl - 2 else 0.9 * max(0.0, (ttl - age) / 2.0)
        verb = EVENT_TEXT.get(ev["event_type"], ev["event_type"])
        text = f"{ev.get('display_name') or ev['label']} {verb}"
        if ev["event_type"] in ("put_down", "seen"):
            text += f" - {ev.get('location', '')}"
        (tw, th), base = cv2.getTextSize(text, FONT, 0.55 * s, 1)
        bw, bh = tw + int(44 * s), th + base + int(18 * s)
        x = w - bw - int(16 * s)
        y -= bh
        _rounded(img, x, y, x + bw, y + bh, int(12 * s), IVORY, 0.94 * alpha / 0.9)
        cv2.circle(img, (x + int(18 * s), y + bh // 2), max(4, int(6 * s)), item_color(ev["label"]), -1, AA)
        _text(img, text, (x + int(34 * s), y + bh // 2 + th // 2 - 1), 0.55 * s, INK, 1)
        y -= int(8 * s)
        shown += 1


def draw_candidates(img, candidates, s: float) -> None:
    """Debug view (key D): every item the model considered, with its raw score — even below threshold."""
    for c in candidates or []:
        x1, y1, x2, y2 = [int(v) for v in c.box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (150, 150, 150), 1, AA)
        _text(img, f"{c.label} {int(round(c.confidence * 100))}%", (x1 + 3, max(12, y2 - 5)), 0.42 * s, (255, 255, 255), 1)


def render(frame: np.ndarray, result, info: Optional[dict] = None, recent_events: Iterable[dict] = (), show_anchors: bool = True, show_idle: bool = True, candidates=None) -> np.ndarray:
    img = frame.copy()
    s = _scale(img)
    if candidates:
        draw_candidates(img, candidates, s)
    if show_anchors:
        draw_anchors(img, result.anchors, s)
    draw_zones(img, getattr(result, "zones", []), s)
    draw_hands(img, result.hands, s)
    draw_items(img, result.items, s, show_idle)
    if info is not None:
        draw_hud(img, info, s)
    draw_toasts(img, recent_events, s)
    return img
