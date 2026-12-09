"""The Findora Vision pipeline — one call per video frame.

    frame ──► low-light boost (CLAHE) when the room is dark
          ──► YOLOE-26 open-vocabulary detector (items, hands, faces, furniture)
          ──► MediaPipe hand landmarks (merged with detector hands)
          ──► hand-zoom pass: re-detect inside each hand area at high resolution
              (small things like keys become 3-5x bigger for the model)
          ──► ByteTrack-style tracker (stable IDs)
          ──► My Items: DINOv2 item fingerprint -> "Car key" vs "House key" (voting over frames)
          ──► interaction engine (picked up / put down / carried away / seen)
          ──► location reasoning (named zones > furniture > position in view)
          ──► privacy filter (faces blurred) ──► DetectionEvent ──► memory sinks
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np

from .config import VisionConfig, load_zones_for, resolve_path
from .contracts import DetectionEvent, GeoPoint
from .detector import Detection, Detector, suppress_cross_class
from .geometry import center as box_center, diag as frame_diag, expand, iou, point_box_distance
from .hands import Hand, build_hand_tracker, merge_hands
from .interaction import InteractionEngine, ItemEvent, item_is_relevant, near_hand
from .location import describe_location, zone_boxes
from .privacy import crop_with_context, encode_jpeg_b64, privacy_filter
from .reid import ItemRegistry, Match, TrackIdentity, build_registry, square_crop
from .sinks import EventSink
from .tracker import ObjectTracker

log = logging.getLogger("findora.pipeline")


def _frame_sharpness(frame: np.ndarray) -> float:
    """Laplacian variance sharpness score (higher = crisper frame)."""
    if frame is None or frame.size == 0:
        return 0.0
    h, w = frame.shape[:2]
    if max(h, w) > 480:
        s = 480.0 / max(h, w)
        frame = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _is_lens_blocked(frame: np.ndarray) -> bool:
    """Detect covered/pocket collar lens (very dark and virtually flat variance)."""
    if frame is None or frame.size == 0:
        return True
    small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(gray.mean()) < 10.0 and float(gray.std()) < 6.0


def _dominant_color_name(frame: np.ndarray, box) -> Optional[str]:
    """Infer a concise color tag (black, brown, blue, etc.) from the inner crop of a box."""
    if frame is None or frame.size == 0 or len(box) < 4:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return None
    # Inset by 20% to focus on the item rather than the desk/table behind it.
    ix1, iy1 = max(0, x1 + int(0.2 * bw)), max(0, y1 + int(0.2 * bh))
    ix2, iy2 = min(w, x2 - int(0.2 * bw)), min(h, y2 - int(0.2 * bh))
    crop = frame[iy1:iy2, ix1:ix2] if ix2 > ix1 and iy2 > iy1 else frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        return None
    if max(crop.shape[:2]) > 48:
        crop = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    med_h, med_s, med_v = [float(v) for v in np.median(hsv.reshape(-1, 3), axis=0)]
    if med_s < 42:
        if med_v < 58:
            return "black"
        if med_v > 188:
            return "white"
        return "gray"
    if med_h <= 10 or med_h >= 168:
        return "red"
    if med_h <= 24:
        return "brown" if med_v < 140 else "orange"
    if med_h <= 36:
        return "yellow"
    if med_h <= 84:
        return "green"
    if med_h <= 130:
        return "blue"
    if med_h <= 152:
        return "purple"
    return "pink"


@dataclass
class ItemView:
    track_id: Optional[int]
    label: str  # detector category, e.g. "keys"
    display: str  # "Keys", or the personal item name, e.g. "Car key"
    bbox: list[float]
    confidence: float
    status: str  # in_hand | placed | seen | idle | new
    near_hand: bool
    visible: bool = True
    relevant: bool = True
    instance_id: Optional[str] = None  # registered personal item id, e.g. "car_key"
    match_score: float = 0.0
    color: Optional[str] = None

    def to_dict(self) -> dict:
        out = {
            "track_id": self.track_id,
            "label": self.instance_id or self.label,
            "category": self.label,
            "instance_id": self.instance_id,
            "display": self.display,
            "bbox": [round(float(v), 1) for v in self.bbox],
            "confidence": round(float(self.confidence), 3),
            "match_score": round(float(self.match_score), 3),
            "status": self.status,
            "near_hand": self.near_hand,
            "visible": self.visible,
            "relevant": self.relevant,
        }
        if self.color:
            out["color"] = self.color
        return out


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    width: int
    height: int
    items: list[ItemView] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    hands: list[Hand] = field(default_factory=list)
    events: list[DetectionEvent] = field(default_factory=list)
    inference_ms: float = 0.0
    total_ms: float = 0.0
    zoom_passes: int = 0
    zones: list = field(default_factory=list)  # [(name, pixel box, relation)]
    low_light: bool = False
    pov_status: Optional[str] = None

    @property
    def anchors(self) -> list[Detection]:
        return [d for d in self.detections if d.kind == "anchor"]

    @property
    def faces(self) -> list[Detection]:
        return [d for d in self.detections if d.kind == "face"]

    def to_dict(self, include_event_images: bool = False, include_anchors: bool = True) -> dict:
        evs = []
        for e in self.events:
            d = e.model_dump(mode="json")
            if not include_event_images:
                d.pop("snapshot_jpeg_b64", None)
                d.pop("crop_jpeg_b64", None)
                if isinstance(d.get("extra"), dict):
                    d["extra"].pop("pov_storyboard_b64", None)
            evs.append(d)
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "width": self.width,
            "height": self.height,
            "items": [i.to_dict() for i in self.items],
            "hands": [h.to_dict() for h in self.hands],
            "anchors": [d.to_dict() for d in self.anchors] if include_anchors else [],
            "faces": [d.to_dict() for d in self.faces],
            "zones": [{"name": n, "bbox": [round(v, 1) for v in b], "relation": r} for n, b, r in self.zones],
            "events": evs,
            "inference_ms": round(self.inference_ms, 1),
            "total_ms": round(self.total_ms, 1),
            "zoom_passes": self.zoom_passes,
            "low_light": self.low_light,
            "pov_status": self.pov_status,
        }


_DETECTORS: dict[tuple, Detector] = {}


def _load_detector(cfg: VisionConfig, path, labels=None, providers: Optional[str] = None) -> Detector:
    providers = providers or cfg.model.providers
    look_for = tuple(sorted(cfg.detection.look_for))
    key = (str(path), str(labels), providers, cfg.model.threads, cfg.detection.conf, cfg.detection.iou, tuple(sorted(cfg.detection.class_conf.items())), look_for)
    if key not in _DETECTORS:
        priority = set(cfg.detection.look_for) if cfg.detection.look_for else None
        det = Detector(
            path,
            labels,
            conf=cfg.detection.conf,
            iou=cfg.detection.iou,
            class_conf=cfg.detection.class_conf,
            max_detections=cfg.detection.max_detections,
            threads=cfg.model.threads,
            providers=providers,
            priority_labels=priority,
        )
        if det.accelerated and not _self_test(det):
            log.warning("%s on %s failed the startup self-test (some graphics drivers give wrong results) — using the CPU instead", det.model_path.name, det.providers[0])
            det = Detector(path, labels, conf=cfg.detection.conf, iou=cfg.detection.iou, class_conf=cfg.detection.class_conf,
                           max_detections=cfg.detection.max_detections, threads=cfg.model.threads, providers="cpu", priority_labels=priority)
        _DETECTORS[key] = det
    return _DETECTORS[key]


def _self_test(det: Detector) -> bool:
    """Run the model on a bundled photo of a wallet in a hand; a healthy model must find it."""
    sample = resolve_path("samples/hand_with_wallet.jpg")
    img = cv2.imread(str(sample)) if sample.exists() else None
    if img is None:
        return True
    try:
        return any(d.label == "wallet" for d in det.detect(img))
    except Exception:
        return False


def build_detector(cfg: VisionConfig, purpose: str = "live") -> Detector:
    """Choose the detector model.

    purpose="photo": the most accurate model (single photos are not time critical).
    purpose="live":  model.path, or with "auto" the Large model if this computer runs it
                     fast enough for live video (GPU / Apple Neural Engine / fast CPU),
                     otherwise the Medium model.
    """
    mc = cfg.model
    if purpose == "photo" and mc.photo_path:
        p = resolve_path(mc.photo_path)
        if p.exists():
            return _load_detector(cfg, p)
    if mc.path != "auto":
        return _load_detector(cfg, resolve_path(mc.path), resolve_path(mc.labels) if mc.labels else None)
    large, medium = resolve_path(mc.large), resolve_path(mc.medium)
    if large.exists():
        det = _load_detector(cfg, large)
        ms = det.benchmark(3)
        if ms <= mc.max_live_ms or not medium.exists():
            log.info("Live model: %s (%.0f ms per frame on %s)", large.name, ms, det.providers[0])
            return det
        log.info(
            "Large model needs %.0f ms per frame here -> using %s for smooth live video (photos still use the Large model)",
            ms,
            medium.name,
        )
    if medium.exists():
        det = _load_detector(cfg, medium)
        if det.accelerated:
            ms = det.benchmark(3)
            if ms > mc.max_live_ms:  # e.g. an old integrated GPU can be slower than the CPU
                cpu = _load_detector(cfg, medium, providers="cpu")
                cpu_ms = cpu.benchmark(3)
                if cpu_ms < ms:
                    log.info("CPU is faster than %s here (%.0f vs %.0f ms) — using the CPU", det.providers[0], cpu_ms, ms)
                    return cpu
        return det
    raise FileNotFoundError(f"No detector model found. Expected {large} or {medium} (they ship inside the zip under models/).")


def merge_detections(base: list[Detection], extra: list[Detection], iou_thr: float = 0.45, priority_labels: Optional[set[str]] = None) -> list[Detection]:
    """Merge zoom-pass detections into the full-frame ones (same label + overlap -> keep the stronger)."""
    out = list(base)
    for d in extra:
        dup = None
        for i, b in enumerate(out):
            if b.label == d.label and iou(b.box, d.box) >= iou_thr:
                dup = i
                break
        if dup is None:
            out.append(d)
        elif d.confidence > out[dup].confidence:
            out[dup] = d
    out.sort(key=lambda d: -d.confidence)
    return suppress_cross_class(out, priority_labels=priority_labels)


def enhance_if_dark(frame: np.ndarray, threshold: float) -> tuple[np.ndarray, bool]:
    """Brighten dark frames with CLAHE on the lightness channel (keeps colours natural)."""
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    if float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) >= threshold:
        return frame, False
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lum, a, b = cv2.split(lab)
    lum = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lum)
    lut = np.clip(((np.arange(256) / 255.0) ** 0.8) * 255.0, 0, 255).astype(np.uint8)  # gentle gamma lift
    return cv2.cvtColor(cv2.merge((cv2.LUT(lum, lut), a, b)), cv2.COLOR_LAB2BGR), True


class FindoraPipeline:
    def __init__(
        self,
        cfg: Optional[VisionConfig] = None,
        detector: Optional[Detector] = None,
        sink: Optional[EventSink] = None,
        hand_backend: Optional[str] = None,
        camera_id: Optional[str] = None,
        camera_name: Optional[str] = None,
        user_id: Optional[str] = None,
        registry: Optional[ItemRegistry] = None,
    ):
        self.cfg = cfg or VisionConfig.load()
        self.detector = detector or build_detector(self.cfg)
        self.sink = sink
        hc = self.cfg.hands
        self.hand_tracker, self.hand_backend = build_hand_tracker(
            hand_backend or hc.backend, resolve_path(hc.model_path), hc.max_hands, hc.min_confidence, video_mode=True
        )
        self._image_hands = None  # lazily created IMAGE-mode landmarker for single photos
        self.tracker = ObjectTracker(self.cfg.tracker)
        self.engine = InteractionEngine(self.cfg.interaction)
        self.camera_id = camera_id or self.cfg.camera.camera_id
        self.camera_name = camera_name or self.cfg.camera.camera_name
        self.user_id = user_id or self.cfg.memory.user_id
        self.gps: Optional[GeoPoint] = None  # latest device position sent by the app (only if the user allowed it)
        self.zones = []
        self.refresh_zones()
        self.registry = registry if registry is not None else build_registry(self.cfg, resolve_path)
        self.identities: dict[int, TrackIdentity] = {}
        self._ident_alive: dict[int, float] = {}
        self.model_has_faces = bool(self.detector.labels_of_kind("face"))
        # Live video may run on the Medium model for speed; then the Large model re-checks the
        # region around the hands (where the items are), giving Large accuracy at near-Medium speed.
        self.refine_detector: Optional[Detector] = None
        if self.cfg.detection.refine_with_large:
            try:
                big = build_detector(self.cfg, "photo")
                if big.model_path != self.detector.model_path:
                    self.refine_detector = big
            except Exception as exc:  # pragma: no cover
                log.info("no Large refinement: %s", exc)
        self._last_refine = -1e9
        self._refine_every = self.cfg.detection.refine_interval_seconds
        self.candidates: list[Detection] = []
        self.recent_events: deque = deque(maxlen=50)
        self._pov_buffer: deque = deque(maxlen=18)
        self._last_pov_capture: float = -1e9
        self.frame_index = 0
        self.fps = 0.0
        self._last_time: Optional[float] = None

    # ------------------------------------------------------------------ helpers
    @property
    def hand_only(self) -> bool:
        return self.cfg.interaction.hand_only

    def set_hand_only(self, value: bool) -> None:
        self.cfg.interaction.hand_only = bool(value)

    def refresh_zones(self) -> None:
        """Load named spots for stationary room cameras; wearable collar cams skip fixed room boxes."""
        if self.cfg.interaction.wearable:
            self.zones = []
            return
        room_zones = load_zones_for(self.camera_id, self.camera_name)
        if room_zones:
            self.zones = room_zones
        elif self.camera_id == self.cfg.camera.camera_id and self.camera_name == self.cfg.camera.camera_name:
            self.zones = list(self.cfg.camera.zones)
        else:
            self.zones = []

    def reset(self) -> None:
        self.tracker.reset()
        self.engine.reset()
        self.identities.clear()
        self._pov_buffer.clear()
        self._last_pov_capture = -1e9

    def _prepare(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        dc = self.cfg.detection
        if dc.low_light_boost:
            return enhance_if_dark(frame, dc.low_light_threshold)
        return frame, False

    def _hands(self, frame: np.ndarray, dets: list[Detection], now: float, image_mode: bool = False) -> list[Hand]:
        if self.hand_backend == "none":
            return []
        det_hands = [Hand(list(d.box), d.confidence, source="detector") for d in dets if d.kind == "hand"]
        lm_hands: list[Hand] = []
        if self.hand_backend == "mediapipe":
            try:
                if image_mode:
                    if self._image_hands is None:
                        hc = self.cfg.hands
                        self._image_hands, _ = build_hand_tracker("mediapipe", resolve_path(hc.model_path), hc.max_hands, hc.min_confidence, video_mode=False)
                    lm_hands = self._image_hands.detect(frame) if self._image_hands else []
                else:
                    lm_hands = self.hand_tracker.detect(frame, now * 1000.0)
            except Exception as exc:  # never let the hand model kill the pipeline
                log.warning("hand landmarker failed: %s", exc)
        return merge_hands(lm_hands, det_hands)

    def own_hands(self, hands: list[Hand], width: int, height: int) -> list[Hand]:
        """Wearable (first-person) camera: your own hands enter from the bottom and are big;
        hands of other people are higher up / smaller and are ignored."""
        ic = self.cfg.interaction
        if not ic.wearable:
            return hands
        out = []
        for hd in hands:
            bottom = hd.box[3] / height
            if hd.landmarks is not None:
                bottom = max(bottom, float(hd.landmarks[0][1]) / height)  # wrist
            if bottom >= ic.own_hand_bottom and hd.size / height >= ic.own_hand_min_size:
                out.append(hd)
        return out

    def _focus_boxes(self, now: float) -> list[list[float]]:
        """Items in a hand or just put down: keep looking at them closely until they settle."""
        out = []
        for t in self.tracker.tracks.values():
            st = self.engine.state_of(t.track_id)
            if st is not None and (st.held or (st.last_event in ("picked_up", "put_down") and now - st.last_event_time < 4.0)):
                out.append(list(t.box))
        for mem in self.engine.hidden.values():
            out.append(list(mem.box))
        return out

    def _zoom_pass(self, frame: np.ndarray, dets: list[Detection], hands: list[Hand], now: float = 0.0) -> tuple[list[Detection], int]:
        dc = self.cfg.detection
        regions = [hd.box for hd in sorted(hands, key=lambda x: -x.score)] + self._focus_boxes(now)
        if not regions:
            return dets, 0
        h, w = frame.shape[:2]
        extra: list[Detection] = []
        passes = 0
        det = self.detector
        if self.refine_detector is not None and now - self._last_refine >= self._refine_every:
            det = self.refine_detector
            self._last_refine = now
        elif not dc.hand_zoom:
            return dets, 0
        refine_full = False
        for region in regions[: dc.hand_zoom_max + 1]:
            zx1, zy1, zx2, zy2 = expand(region, dc.hand_zoom_scale, w, h)
            side = max(zx2 - zx1, zy2 - zy1, float(dc.hand_zoom_min_px))
            cx, cy = (zx1 + zx2) / 2, (zy1 + zy2) / 2
            x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            x2, y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
            if x2 - x1 < 32 or y2 - y1 < 32:
                continue
            # Zooming only helps when the crop is clearly smaller than the full frame.
            if (x2 - x1) * (y2 - y1) > 0.6 * w * h:
                refine_full = det is not self.detector  # close-up hand: re-check the whole frame with Large
                continue
            crop = frame[y1:y2, x1:x2]
            passes += 1
            for d in det.detect(crop):
                if d.kind != "target":
                    continue
                d.box = [d.box[0] + x1, d.box[1] + y1, d.box[2] + x1, d.box[3] + y1]
                extra.append(d)
            if det.last_candidates:
                self.candidates += [
                    Detection(c.label, c.kind, c.confidence, [c.box[0] + x1, c.box[1] + y1, c.box[2] + x1, c.box[3] + y1], c.class_index, c.display) for c in det.last_candidates
                ]
        if refine_full:
            passes += 1
            extra += [d for d in det.detect(frame) if d.kind == "target"]
            self.candidates += det.last_candidates
        self._zoom_ms = det.last_inference_ms
        if det is self.refine_detector and passes:
            # Adaptive: on a slow CPU the Large check runs less often, so live video stays smooth.
            self._refine_every = max(dc.refine_interval_seconds, 3.0 * det.last_inference_ms / 1000.0)
        priority = set(dc.look_for) if dc.look_for else None
        return merge_detections(dets, extra, priority_labels=priority), passes

    def _can_identify(self) -> bool:
        return self.registry is not None and self.registry.embedder is not None and bool(self.registry.items)

    def _identify_tracks(self, frame: np.ndarray, tracks, now: float) -> None:
        """Recognise registered personal items on tracked objects (votes over several frames)."""
        for t in tracks:
            self._ident_alive[t.track_id] = now
        for tid in [k for k, v in self._ident_alive.items() if now - v > 30.0]:
            self._ident_alive.pop(tid, None)
            self.identities.pop(tid, None)
        if not self._can_identify():
            return
        cross = self.cfg.my_items.cross_category
        cats = self.registry.categories()
        recheck = self.cfg.my_items.recheck_seconds
        todo = []
        for t in tracks:
            if t.kind != "target" or not t.confirmed or not t.updated or (not cross and t.label not in cats):
                continue
            ident = self.identities.get(t.track_id)
            if ident is None or ident.checks < 3 or now - ident.last_check >= recheck:
                todo.append(t)
        for t in todo[:4]:  # bounded cost per frame
            m = self._identify(t.label, square_crop(frame, t.box))
            self.identities.setdefault(t.track_id, TrackIdentity()).update(m, now)

    def _identify(self, label: str, crop: np.ndarray) -> Match:
        """Which registered item is this? Across all categories unless cross_category is off."""
        mc = self.cfg.my_items
        if not mc.cross_category:
            return self.registry.identify(label, [crop])[0]
        m = self.registry.identify_any([crop])[0]
        if m.item is not None and m.item.category != label and m.score < self.registry.threshold + mc.cross_category_extra:
            return Match(None, m.score, m.margin, m.runner_up)  # not sure enough to overrule the detector
        return m

    @property
    def only_registered(self) -> bool:
        """Only remember recognised registered items (needs at least one registered item)."""
        return self.cfg.my_items.only_registered and self._can_identify()

    def set_only_registered(self, value: bool) -> None:
        self.cfg.my_items.only_registered = bool(value)

    def set_look_for(self, labels) -> None:
        """Which item categories to report, e.g. ["keys", "wallet"]. Empty/None = every category."""
        if isinstance(labels, str):
            labels = labels.split(",")
        self.cfg.detection.look_for = [str(x).strip().lower() for x in (labels or []) if str(x).strip()]

    def looking_for(self, category: str) -> bool:
        wanted = self.cfg.detection.look_for
        return not wanted or category in wanted

    def set_gps(self, value) -> None:
        """Set or clear the device position, e.g. {"lat": 12.97, "lon": 77.59, "accuracy_m": 15}. Bad values clear it."""
        try:
            self.gps = GeoPoint.model_validate(value) if value else None
        except Exception:
            self.gps = None

    def _build_event(self, ie: ItemEvent, frame: np.ndarray, anchors: list[Detection], faces: list[Detection], ident: Optional[TrackIdentity] = None, match: Optional[Match] = None) -> DetectionEvent:
        h, w = frame.shape[:2]
        pc = self.cfg.privacy
        location = describe_location(ie.box, anchors, w, h, self.zones)
        surface_hint = None
        if location.anchor and not any(z.name.lower() == location.anchor for z in (self.zones or [])):
            # Help distinguish which table/desk when no custom spot is named yet: look for nearby companion furniture
            anchor_det = next((a for a in anchors if a.label == location.anchor), None)
            cx, cy = box_center(ie.box)
            companion = None
            companion_d = 0.28 * frame_diag(w, h)
            for a in anchors:
                if a is anchor_det or a.label == location.anchor:
                    continue
                d = point_box_distance(cx, cy, a.box)
                if d < companion_d:
                    companion_d = d
                    companion = a.display or a.label
            if companion:
                surface_hint = f"near {companion}"
            elif anchor_det is not None and (anchor_det.box[2] - anchor_det.box[0]) > 0.35 * max(w, 1):
                rel_x = (cx - anchor_det.box[0]) / max(anchor_det.box[2] - anchor_det.box[0], 1.0)
                if rel_x < 0.35:
                    surface_hint = "left side"
                elif rel_x > 0.65:
                    surface_hint = "right side"
        safe = privacy_filter(frame, [f.box for f in faces], pc.blur_faces, self.model_has_faces)
        cur_sharp = _frame_sharpness(frame) if self.cfg.interaction.wearable else 0.0
        pov_storyboard: list[str] = []
        if self.cfg.interaction.wearable and self._pov_buffer:
            window = [entry for entry in self._pov_buffer if (ie.time - 3.2) <= entry[0] <= (ie.time + 0.05)]
            if window:
                # For put_down / carried_away, prefer crisp frame slightly before turning away; else sharpest overall
                prior = [e for e in window if (ie.time - e[0]) >= 0.15] if ie.event_type in ("put_down", "carried_away") else window
                best_entry = max(prior or window, key=lambda e: e[1])
                if best_entry[1] > max(cur_sharp * 1.15, 1.0):
                    buf_frame = cv2.imdecode(np.frombuffer(best_entry[2], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if buf_frame is not None:
                        safe = privacy_filter(buf_frame, best_entry[3], pc.blur_faces, self.model_has_faces)
                if len(window) >= 2:
                    picks = [window[0], window[len(window) // 2], window[-1]] if len(window) >= 3 else [window[0], window[-1]]
                    seen_ts = set()
                    for ts_p, _, jpg_p, fboxes_p in picks:
                        if ts_p in seen_ts:
                            continue
                        seen_ts.add(ts_p)
                        decoded = cv2.imdecode(np.frombuffer(jpg_p, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if decoded is not None:
                            safe_p = privacy_filter(decoded, fboxes_p, pc.blur_faces, self.model_has_faces)
                            b64_p = encode_jpeg_b64(safe_p, 78, 480)
                            if b64_p:
                                pov_storyboard.append(b64_p)
        snapshot = encode_jpeg_b64(safe, pc.jpeg_quality, pc.snapshot_max_width)
        crop = encode_jpeg_b64(crop_with_context(safe, ie.box), pc.jpeg_quality, 480)
        label, display, extra = ie.label, ie.display, {
            "model": self.detector.model_path.name,
            "hand_backend": self.hand_backend,
            "camera_mode": "wearable" if self.cfg.interaction.wearable else "room",
        }
        if surface_hint:
            extra["surface_hint"] = surface_hint
        color = _dominant_color_name(frame, ie.box)
        if color:
            extra["color"] = color
        if pov_storyboard:
            extra["pov_storyboard_b64"] = pov_storyboard
        inst_id = ident.item_id if ident is not None else (match.item.id if match is not None and match.item is not None else None)
        inst_name = ident.name if ident is not None else (match.item.name if match is not None and match.item is not None else None)
        inst_cat = ident.category if ident is not None else (match.item.category if match is not None and match.item is not None else None)
        category = ie.label
        if inst_id:
            label, display = inst_id, inst_name
            category = inst_cat or ie.label  # the registered item's category wins over the detector's guess
            extra["match_score"] = round(ident.score if ident is not None else match.score, 3)
        return DetectionEvent(
            event_type=ie.event_type,
            label=label,
            display_name=display,
            category=category,
            confidence=float(min(max(ie.confidence, 0.0), 1.0)),
            bbox=[float(v) for v in ie.box],
            frame_width=w,
            frame_height=h,
            track_id=ie.track_id,
            near_hand=ie.near_hand,
            camera_id=self.camera_id,
            camera_name=self.camera_name,
            location=location,
            gps=self.gps,
            timestamp=datetime.fromtimestamp(ie.time, tz=timezone.utc),
            user_id=self.user_id,
            snapshot_jpeg_b64=snapshot,
            crop_jpeg_b64=crop,
            extra=extra,
        )

    def _dispatch(self, events: list[DetectionEvent]) -> None:
        for ev in events:
            self.recent_events.appendleft(
                {
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "label": ev.category or ev.label,
                    "display_name": ev.display_name,
                    "location": ev.location.description,
                    "camera_name": ev.camera_name,
                    "timestamp": ev.timestamp.isoformat(),
                    "confidence": round(ev.confidence, 3),
                }
            )
            log.info("EVENT %-12s %-10s %s (%s)", ev.event_type, ev.display_name or ev.label, ev.location.description, ev.camera_name)
            if self.sink is not None:
                self.sink.emit(ev)

    # ------------------------------------------------------------------ main API
    def process(self, frame: np.ndarray, timestamp: Optional[float] = None, emit: bool = True) -> FrameResult:
        """Process one frame of a live stream (stateful: tracking + interactions)."""
        t0 = time.perf_counter()
        now = float(timestamp) if timestamp is not None else time.time()
        if self._last_time is not None and now > self._last_time:
            inst = 1.0 / (now - self._last_time)
            self.fps = inst if self.fps == 0 else 0.85 * self.fps + 0.15 * inst
        self._last_time = now
        if self.cfg.interaction.wearable and _is_lens_blocked(frame):
            self.frame_index += 1
            return FrameResult(
                self.frame_index, now, frame.shape[1], frame.shape[0], [], [], [], [],
                0.0, (time.perf_counter() - t0) * 1000.0, 0, [], False, "lens_covered",
            )
        frame, boosted = self._prepare(frame)
        h, w = frame.shape[:2]
        pov_status: Optional[str] = None
        if self.cfg.interaction.wearable:
            sharpness = _frame_sharpness(frame)
            pov_status = "motion_blur" if sharpness < 14.0 else ("low_light" if boosted else "sharp")

        dets = self.detector.detect(frame)
        inference = self.detector.last_inference_ms
        self.candidates = list(self.detector.last_candidates)
        hands = self.own_hands(self._hands(frame, dets, now), w, h)
        self._zoom_ms = 0.0
        dets, passes = self._zoom_pass(frame, dets, hands, now)
        inference += self._zoom_ms * passes

        targets = [d for d in dets if d.kind == "target"]
        anchors = [d for d in dets if d.kind == "anchor"]
        faces = [d for d in dets if d.kind == "face"]
        if self.cfg.interaction.wearable and (now - self._last_pov_capture) >= 0.12:
            small = frame
            if max(h, w) > 720:
                sc = 720.0 / max(h, w)
                small = cv2.resize(frame, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
            ok_enc, enc_buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok_enc:
                scale_x = small.shape[1] / max(w, 1)
                scale_y = small.shape[0] / max(h, 1)
                scaled_faces = [[f.box[0] * scale_x, f.box[1] * scale_y, f.box[2] * scale_x, f.box[3] * scale_y] for f in faces]
                self._pov_buffer.append((now, sharpness, enc_buf.tobytes(), scaled_faces))
                self._last_pov_capture = now
        tracks, removed = self.tracker.update(targets, now)
        self._identify_tracks(frame, tracks, now)
        item_events = self.engine.update(tracks, removed, hands, now, w, h)
        only_mine = self.only_registered
        def keep_event(ie) -> bool:
            ident = self.identities.get(ie.track_id)
            mine = ident is not None and ident.item_id is not None
            category = (ident.category or ie.label) if mine else ie.label
            return (mine or not only_mine) and self.looking_for(category)

        events = [self._build_event(ie, frame, anchors, faces, self.identities.get(ie.track_id)) for ie in item_events if keep_event(ie)]
        if emit:
            self._dispatch(events)

        items = []
        for t in tracks:
            if t.kind != "target" or not t.confirmed:
                continue
            status = self.engine.item_status(t.track_id)
            near, _ = near_hand(t.box, hands, self.cfg.interaction, w, h)
            ident = self.identities.get(t.track_id)
            inst = ident.item_id if ident else None
            category = (ident.category or t.label) if inst else t.label
            relevant = item_is_relevant(status, self.hand_only) and (inst is not None or not only_mine) and self.looking_for(category)
            color = _dominant_color_name(frame, t.box) if relevant else None
            items.append(
                ItemView(t.track_id, category, (ident.name if inst else t.display), list(t.box), t.confidence,
                         status, near, t.updated, relevant, inst, ident.score if inst else 0.0, color)
            )
        self.frame_index += 1
        return FrameResult(self.frame_index, now, w, h, items, dets, hands, events, inference, (time.perf_counter() - t0) * 1000.0, passes, zone_boxes(self.zones, w, h), boosted, pov_status)

    def detect_image(self, frame: np.ndarray, emit: bool = False, hand_only: Optional[bool] = None, timestamp: Optional[float] = None,
                     only_registered: Optional[bool] = None) -> FrameResult:
        """Single photo (e.g. an upload from the app). Stateless: no tracking, every item is 'seen'."""
        t0 = time.perf_counter()
        now = float(timestamp) if timestamp is not None else time.time()
        frame, boosted = self._prepare(frame)
        h, w = frame.shape[:2]
        hand_only = self.hand_only if hand_only is None else hand_only
        only_mine = (self.cfg.my_items.only_registered if only_registered is None else only_registered) and self._can_identify()
        dets = self.detector.detect(frame)
        inference = self.detector.last_inference_ms
        self.candidates = list(self.detector.last_candidates)
        hands = self.own_hands(self._hands(frame, dets, now, image_mode=True), w, h)
        self._zoom_ms = 0.0
        self._last_refine = -1e9
        dets, passes = self._zoom_pass(frame, dets, hands, now)
        inference += self._zoom_ms * passes
        anchors = [d for d in dets if d.kind == "anchor"]
        faces = [d for d in dets if d.kind == "face"]
        items, item_events = [], []
        for d in dets:
            if d.kind != "target":
                continue
            near, _ = near_hand(d.box, hands, self.cfg.interaction, w, h)
            m = self._identify(d.label, square_crop(frame, d.box)) if self._can_identify() else Match(None, 0.0, 0.0)
            label = m.item.category if m.item else d.label
            relevant = (near or not hand_only) and (m.item is not None or not only_mine) and self.looking_for(label)
            name = m.item.name if m.item else (d.display or d.label)
            color = _dominant_color_name(frame, d.box) if relevant else None
            items.append(ItemView(None, label, name, list(d.box), d.confidence, "in_hand" if near else "seen", near, True, relevant, m.item.id if m.item else None, m.score if m.item else 0.0, color))
            if relevant:
                item_events.append((ItemEvent("seen", -1, d.label, d.display or d.label, list(d.box), d.confidence, near, now), m))
        events = [self._build_event(ie, frame, anchors, faces, None, m) for ie, m in item_events]
        for ev in events:
            ev.track_id = None
        if emit:
            self._dispatch(events)
        self.frame_index += 1
        return FrameResult(self.frame_index, now, w, h, items, dets, hands, events, inference, (time.perf_counter() - t0) * 1000.0, passes, zone_boxes(self.zones, w, h), boosted)

    def close(self) -> None:
        for ht in (self.hand_tracker, self._image_hands):
            if ht is not None:
                ht.close()
