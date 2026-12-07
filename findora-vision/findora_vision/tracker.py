"""Multi-object tracker (ByteTrack-style, dependency free).

Gives every physical object a stable ID across frames so that
  * one object = one memory record (not 30 records per second), and
  * we can reason about its history (was it in a hand? is it resting now?).

Association is done in two stages like ByteTrack: confident detections first,
then low-confidence ones are used only to keep existing tracks alive (this is
what keeps an object tracked while a hand partially covers it).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from .config import TrackerConfig
from .detector import Detection
from .geometry import center, iou


@dataclass
class Track:
    track_id: int
    label: str
    kind: str
    display: str
    box: list[float]
    confidence: float
    first_seen: float
    last_seen: float
    hits: int = 1
    confirmed: bool = False
    updated: bool = True
    needed_hits: int = 2  # frames needed before the track is shown/used (more for weak starts)  # matched in the latest frame
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels / second of the centre
    history: deque = field(default_factory=lambda: deque(maxlen=90))  # (t, cx, cy)

    def predicted_box(self, now: float) -> list[float]:
        dt = max(0.0, min(now - self.last_seen, 1.0))
        vx, vy = self.velocity
        return [self.box[0] + vx * dt, self.box[1] + vy * dt, self.box[2] + vx * dt, self.box[3] + vy * dt]

    def displacement_since(self, since: float) -> float:
        """Max distance of the centre from its latest position over the window [since, now]."""
        pts = [(x, y) for (t, x, y) in self.history if t >= since]
        if len(pts) < 2:
            return 0.0
        lx, ly = pts[-1]
        return max(((x - lx) ** 2 + (y - ly) ** 2) ** 0.5 for x, y in pts)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "label": self.label,
            "display": self.display,
            "bbox": [round(float(v), 1) for v in self.box],
            "confidence": round(float(self.confidence), 3),
            "confirmed": self.confirmed,
        }


def _similarity(track: Track, det: Detection, now: float) -> float:
    pb = track.predicted_box(now)
    s = iou(pb, det.box)
    if s > 0:
        return s
    # Fast motion at low FPS: fall back to centre distance (scored lower than any real overlap).
    tx, ty = center(pb)
    dx, dy = center(det.box)
    size = max(pb[2] - pb[0], pb[3] - pb[1], det.box[2] - det.box[0], det.box[3] - det.box[1], 1.0)
    d = ((tx - dx) ** 2 + (ty - dy) ** 2) ** 0.5
    return max(0.0, 1.0 - d / (1.5 * size)) * 0.5


class ObjectTracker:
    def __init__(self, cfg: Optional[TrackerConfig] = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def _match(self, tracks: list[Track], dets: list[Detection], now: float) -> tuple[list[tuple[Track, Detection]], list[Track], list[Detection]]:
        pairs = []
        for ti, t in enumerate(tracks):
            for di, d in enumerate(dets):
                if t.label != d.label:
                    continue
                s = _similarity(t, d, now)
                if s >= self.cfg.match_iou:
                    pairs.append((s, ti, di))
        pairs.sort(key=lambda p: -p[0])
        used_t, used_d, matches = set(), set(), []
        for s, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((tracks[ti], dets[di]))
        rest_t = [t for i, t in enumerate(tracks) if i not in used_t]
        rest_d = [d for i, d in enumerate(dets) if i not in used_d]
        return matches, rest_t, rest_d

    def _apply(self, track: Track, det: Detection, now: float) -> None:
        old_c = center(track.box)
        dt = now - track.last_seen
        a = 0.7  # smoothing: favour the new measurement, damp jitter
        track.box = [a * n + (1 - a) * o for n, o in zip(det.box, track.box)]
        new_c = center(track.box)
        if dt > 1e-3:
            vx = (new_c[0] - old_c[0]) / dt
            vy = (new_c[1] - old_c[1]) / dt
            track.velocity = (0.5 * vx + 0.5 * track.velocity[0], 0.5 * vy + 0.5 * track.velocity[1])
        track.confidence = det.confidence
        track.last_seen = now
        track.hits += 1
        track.updated = True
        track.history.append((now, new_c[0], new_c[1]))
        if track.hits >= track.needed_hits:
            track.confirmed = True

    def update(self, detections: list[Detection], now: float) -> tuple[list[Track], list[Track]]:
        """Feed this frame's detections. Returns (alive_tracks, removed_tracks)."""
        for t in self.tracks.values():
            t.updated = False
        high = [d for d in detections if d.confidence >= self.cfg.high_conf]
        low = [d for d in detections if d.confidence < self.cfg.high_conf]

        active = list(self.tracks.values())
        m1, rest_tracks, rest_high = self._match(active, high, now)
        for t, d in m1:
            self._apply(t, d, now)
        m2, rest_tracks, rest_low = self._match(rest_tracks, low, now)
        for t, d in m2:
            self._apply(t, d, now)

        # Every detection that passed its class threshold may start a track. Weak starts
        # (typical for keys / a wallet half-covered by fingers on a webcam) need one extra
        # consistent frame before they are confirmed, which filters one-frame false boxes.
        for d in rest_high + rest_low:
            t = Track(
                track_id=self._next_id,
                label=d.label,
                kind=d.kind,
                display=d.display or d.label,
                box=list(d.box),
                confidence=d.confidence,
                first_seen=now,
                last_seen=now,
                confirmed=self.cfg.min_hits <= 1 and d.confidence >= self.cfg.high_conf,
                needed_hits=self.cfg.min_hits if d.confidence >= self.cfg.high_conf else self.cfg.min_hits + 1,
            )
            t.history.append((now, *center(d.box)))
            self.tracks[t.track_id] = t
            self._next_id += 1

        removed = [t for t in self.tracks.values() if now - t.last_seen > self.cfg.max_age_seconds]
        for t in removed:
            del self.tracks[t.track_id]
        return list(self.tracks.values()), removed
