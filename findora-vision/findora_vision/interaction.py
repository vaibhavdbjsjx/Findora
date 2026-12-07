"""Hand-object interaction engine — the "memory moments" detector.

For every tracked personal item it decides *what happened*:

    picked_up     the item has been in a hand for a few frames
    put_down      the item left the hand and has been resting still for a moment
                  (THIS is the memory you want: "keys were put down on the table")
    carried_away  the item was in a hand and then left the camera view with it
    seen          periodic "still here" heartbeat for items we already know

Project requirement: "detect objects only near the hand area". In hand-only
mode (default) an item is ignored until a hand touches it; from then on it is
followed until it is put down or carried away.

Occlusion handling: keys inside a closed fist often vanish from the detector.
If a held item disappears while a hand is still in view we keep it "in hand"
and re-attach it when it reappears, instead of reporting it as gone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import InteractionConfig
from .geometry import diag, expand, intersection, area, point_box_distance
from .hands import Hand
from .tracker import Track


@dataclass
class ItemState:
    track_id: int
    label: str
    held: bool = False
    activated: bool = False  # has been handled by a hand at least once
    near_count: int = 0
    far_since: Optional[float] = None
    last_event: Optional[str] = None
    last_event_time: float = 0.0
    last_seen_emit: float = float("-inf")  # so the first sighting is reported immediately


@dataclass
class HeldMemory:
    """A held item that is currently hidden (e.g. inside a fist)."""

    label: str
    display: str
    box: list[float]
    confidence: float
    track_id: int
    lost_at: float


@dataclass
class ItemEvent:
    event_type: str
    track_id: int
    label: str
    display: str
    box: list[float]
    confidence: float
    near_hand: bool
    time: float = field(default_factory=time.time)


def near_hand(box: list[float], hands: list[Hand], cfg: InteractionConfig, width: int, height: int) -> tuple[bool, float]:
    """Is this object inside the hand area? Returns (near, score 0..1)."""
    best = 0.0
    obj_area = max(area(box), 1.0)
    for h in hands:
        zone = expand(h.box, cfg.hand_zone_scale, width, height)
        overlap = intersection(box, zone) / obj_area
        # Big items (phone, wallet) held by a small hand: most of the *hand* overlaps the item.
        hand_overlap = intersection(box, h.box) / max(area(h.box), 1.0)
        score = overlap
        if hand_overlap >= 0.3:
            score = max(score, cfg.near_overlap, hand_overlap)
        # Contact: a big item that the hand box directly touches is being held (fingers often hide behind it).
        if hand_overlap > 0 and obj_area >= 0.5 * area(h.box):
            score = max(score, cfg.near_overlap)
        tips = h.fingertips()
        if len(tips):
            d = min(point_box_distance(float(x), float(y), box) for x, y in tips)
            tip_score = max(0.0, 1.0 - d / max(cfg.fingertip_ratio * h.size, 1.0))
            score = max(score, tip_score)
        best = max(best, score)
    return best >= cfg.near_overlap, float(min(best, 1.0))


class InteractionEngine:
    def __init__(self, cfg: Optional[InteractionConfig] = None):
        self.cfg = cfg or InteractionConfig()
        self.states: dict[int, ItemState] = {}
        self.hidden: dict[str, HeldMemory] = {}  # label -> held item that is out of sight
        self.last_hand_time: float = 0.0

    def reset(self) -> None:
        self.states.clear()
        self.hidden.clear()

    def state_of(self, track_id: int) -> Optional[ItemState]:
        return self.states.get(track_id)

    def _emit(self, st: ItemState, kind: str, track: Track, near: bool, now: float, out: list[ItemEvent]) -> None:
        st.last_event, st.last_event_time = kind, now
        if kind == "seen":
            st.last_seen_emit = now
        out.append(ItemEvent(kind, track.track_id, track.label, track.display, list(track.box), track.confidence, near, now))

    def update(self, tracks: list[Track], removed: list[Track], hands: list[Hand], now: float, width: int, height: int) -> list[ItemEvent]:
        cfg = self.cfg
        events: list[ItemEvent] = []
        if hands:
            self.last_hand_time = now
        frame_diag = diag(width, height)

        for track in tracks:
            if track.kind != "target" or not track.confirmed:
                continue
            st = self.states.get(track.track_id)
            if st is None:
                st = self.states[track.track_id] = ItemState(track.track_id, track.label)
                mem = self.hidden.pop(track.label, None)
                if mem is not None:  # a hidden held item re-appeared -> same physical object, still "in hand"
                    st.held = st.activated = True
                    st.last_event, st.last_event_time = "picked_up", mem.lost_at
            if not track.updated:
                if st.held and now - track.last_seen >= cfg.lost_seconds:
                    self._hide_or_carry(st, track, now, events)
                continue

            near, _ = near_hand(track.box, hands, cfg, width, height)
            if near:
                st.near_count += 1
                st.far_since = None
                if not st.held and st.near_count >= cfg.confirm_frames:
                    st.held = st.activated = True
                    self._emit(st, "picked_up", track, True, now, events)
            else:
                st.near_count = 0
                if st.held:
                    if st.far_since is None:
                        st.far_since = now
                    resting = track.displacement_since(now - cfg.settle_seconds) <= cfg.still_ratio * frame_diag
                    if now - st.far_since >= cfg.settle_seconds and resting:
                        st.held = False
                        self._emit(st, "put_down", track, False, now, events)
                        st.last_seen_emit = now
                elif (st.activated or not cfg.hand_only) and now - st.last_seen_emit >= cfg.seen_interval_seconds:
                    self._emit(st, "seen", track, False, now, events)

        for track in removed:
            st = self.states.pop(track.track_id, None)
            if st is not None and st.held:
                self._hide_or_carry(st, track, now, events)

        # Hidden held items: hand gone (or too long) -> the item was carried away.
        for label, mem in list(self.hidden.items()):
            hand_gone = now - self.last_hand_time >= cfg.lost_seconds
            if hand_gone or now - mem.lost_at >= 15.0:
                del self.hidden[label]
                events.append(ItemEvent("carried_away", mem.track_id, mem.label, mem.display, mem.box, mem.confidence, True, now))
        return events

    def _hide_or_carry(self, st: ItemState, track: Track, now: float, events: list[ItemEvent]) -> None:
        """A held item vanished. If a hand is still visible it is probably just hidden in the hand."""
        st.held = False
        hand_visible = now - self.last_hand_time < self.cfg.lost_seconds
        if hand_visible and track.label not in self.hidden:
            self.hidden[track.label] = HeldMemory(track.label, track.display, list(track.box), track.confidence, track.track_id, now)
        else:
            st.last_event, st.last_event_time = "carried_away", now
            events.append(ItemEvent("carried_away", track.track_id, track.label, track.display, list(track.box), track.confidence, True, now))

    def item_status(self, track_id: int) -> str:
        st = self.states.get(track_id)
        if st is None:
            return "new"
        if st.held:
            return "in_hand"
        if st.last_event == "put_down":
            return "placed"
        return "seen" if st.activated else "idle"


def item_is_relevant(status: str, hand_only: bool) -> bool:
    """In hand-only mode we only show/record items a hand has interacted with."""
    return (not hand_only) or status in ("in_hand", "placed", "seen")


__all__ = ["InteractionEngine", "ItemEvent", "ItemState", "near_hand", "item_is_relevant"]

_ = np  # numpy kept as a public dependency of this module's callers
