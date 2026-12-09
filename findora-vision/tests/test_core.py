"""Unit tests that need no model: geometry, decoding, tracking, interaction logic, location, sinks."""

import json

import httpx
import numpy as np

from findora_vision.config import InteractionConfig, TrackerConfig
from findora_vision.contracts import DetectionEvent
from findora_vision.detector import ClassInfo, Detection, Detector, LetterboxInfo, letterbox, unletterbox
from findora_vision.geometry import expand, iou, iou_matrix, region_name
from findora_vision.hands import Hand
from findora_vision.interaction import InteractionEngine, near_hand
from findora_vision.location import describe_location
from findora_vision.sinks import HttpSink, JsonlSink, MultiSink
from findora_vision.tracker import ObjectTracker

W, H = 1280, 720


# ---------------------------------------------------------------- geometry
def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-6
    m = iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10]]))
    assert m.shape == (1, 2) and abs(m[0, 1] - 1 / 3) < 1e-6


def test_expand_and_region():
    assert expand([10, 10, 20, 20], 2.0) == [5, 5, 25, 25]
    assert region_name([0, 0, 10, 10], W, H) == "top left"
    assert region_name([600, 330, 680, 390], W, H) == "center"
    assert region_name([1200, 650, 1270, 710], W, H) == "bottom right"


# ---------------------------------------------------------------- detector decoding
def _fake_detector(classes):
    d = Detector.__new__(Detector)
    d.classes = [ClassInfo(i, lbl, kind, lbl.title(), "", 0.25) for i, (lbl, kind) in enumerate(classes)]
    d.num_classes = len(classes)
    d.thresholds = np.full(len(classes), 0.25, dtype=np.float32)
    d.iou = 0.5
    d.max_detections = 100
    return d


def test_letterbox_roundtrip():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out, info = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    boxes = np.array([[100.0, 180.0, 200.0, 280.0]])  # model space
    back = unletterbox(boxes, info)
    assert np.allclose(back, [[100, 100, 200, 200]], atol=1.0)


def test_decode_raw_with_nms_and_threshold():
    d = _fake_detector([("keys", "target"), ("hand", "hand")])
    n = 8400
    out = np.zeros((1, 4 + 2 + 32, n), dtype=np.float32)
    # two overlapping 'keys' candidates and one 'hand'
    out[0, :4, 0] = [320, 320, 40, 40]
    out[0, 4, 0] = 0.9
    out[0, :4, 1] = [322, 321, 40, 40]
    out[0, 4, 1] = 0.6
    out[0, :4, 2] = [100, 100, 80, 80]
    out[0, 5, 2] = 0.7
    out[0, :4, 3] = [500, 500, 30, 30]
    out[0, 4, 3] = 0.1  # below threshold
    dets = d.postprocess(out, LetterboxInfo(1.0, 0.0, 0.0, 640, 640))
    labels = sorted((x.label, round(x.confidence, 1)) for x in dets)
    assert labels == [("hand", 0.7), ("keys", 0.9)]
    keys = [x for x in dets if x.label == "keys"][0]
    assert np.allclose(keys.box, [300, 300, 340, 340])


def test_decode_end2end_layout():
    d = _fake_detector([("keys", "target"), ("wallet", "target")])
    out = np.zeros((1, 300, 6 + 32), dtype=np.float32)
    out[0, 0, :6] = [10, 10, 50, 50, 0.8, 1]
    out[0, 1, :6] = [60, 60, 90, 90, 0.05, 0]
    dets = d.postprocess(out, LetterboxInfo(1.0, 0.0, 0.0, 640, 640))
    assert [(x.label, x.box) for x in dets] == [("wallet", [10.0, 10.0, 50.0, 50.0])]


def test_cross_class_duplicates_are_suppressed():
    from findora_vision.detector import suppress_cross_class

    a = Detection("keys", "target", 0.8, [0, 0, 100, 100])
    b = Detection("glasses", "target", 0.5, [2, 2, 100, 100])
    c = Detection("hand", "hand", 0.7, [0, 0, 100, 100])
    kept = suppress_cross_class([a, c, b])
    assert [k.label for k in kept] == ["keys", "hand"]
    # When priority_labels (look_for) is set, an ignored class never suppresses an active class
    ignored_stronger = Detection("glasses", "target", 0.7, [0, 0, 100, 100])
    wanted_weaker = Detection("keys", "target", 0.5, [2, 2, 100, 100])
    kept_pri = suppress_cross_class([ignored_stronger, wanted_weaker], priority_labels={"keys", "wallet", "phone", "bottle", "watch"})
    assert [k.label for k in kept_pri] == ["keys"]


# ---------------------------------------------------------------- tracker
def det(label, box, conf=0.8, kind="target"):
    return Detection(label, kind, conf, list(box), display=label.title())


def test_tracker_keeps_id_while_moving():
    tr = ObjectTracker(TrackerConfig(min_hits=2))
    ids = set()
    for i in range(10):
        alive, _ = tr.update([det("keys", [100 + 8 * i, 100, 160 + 8 * i, 160])], now=i * 0.1)
        ids.update(t.track_id for t in alive)
    assert ids == {1}
    assert tr.tracks[1].confirmed


def test_tracker_separates_labels_and_removes_old():
    tr = ObjectTracker(TrackerConfig(min_hits=1, max_age_seconds=1.0))
    alive, _ = tr.update([det("keys", [0, 0, 50, 50]), det("wallet", [5, 5, 55, 55])], now=0)
    assert len(alive) == 2
    alive, removed = tr.update([], now=2.0)
    assert not alive and len(removed) == 2


def test_tracker_low_conf_keeps_track_alive_and_weak_starts_need_more_frames():
    tr = ObjectTracker(TrackerConfig(min_hits=2, high_conf=0.5))
    tr.update([det("keys", [0, 0, 50, 50], 0.9)], now=0)
    alive, _ = tr.update([det("keys", [2, 2, 52, 52], 0.3)], now=0.1)
    assert len(alive) == 1 and alive[0].updated and alive[0].confirmed
    # A wallet that only ever scores 0.3 (fingers covering it) must still be tracked ...
    for i in range(3):
        alive, _ = tr.update([det("wallet", [300, 300, 350, 350], 0.3)], now=0.2 + i * 0.1)
    w = [t for t in alive if t.label == "wallet"]
    assert w and w[0].confirmed, "weak but consistent detections must become a confirmed track"
    # ... but a single weak flash is not confirmed
    alive, _ = tr.update([det("phone", [600, 600, 650, 650], 0.3)], now=0.6)
    assert not [t for t in alive if t.label == "phone" and t.confirmed]


# ---------------------------------------------------------------- interaction engine
def hand_at(box, tips=True):
    lm = None
    if tips:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        lm = np.array([[cx, cy]] * 21, dtype=np.float32)
    return Hand(list(box), 0.9, "Right", lm)


def run(seq, cfg=None):
    """seq: list of (time, [detections], [hands]). Returns emitted event types in order."""
    tr = ObjectTracker(TrackerConfig(min_hits=2))
    eng = InteractionEngine(cfg or InteractionConfig(confirm_frames=3, settle_seconds=0.6, lost_seconds=1.0))
    out = []
    for t, dets, hands in seq:
        alive, removed = tr.update(dets, t)
        out += [(round(t, 2), e.event_type, e.label) for e in eng.update(alive, removed, hands, t, W, H)]
    return out, eng


def test_pick_up_then_put_down():
    keys = [400, 400, 440, 440]
    seq = []
    t = 0.0
    for _ in range(6):  # hand holding the keys
        seq.append((t, [det("keys", keys)], [hand_at([380, 380, 470, 470])]))
        t += 0.1
    for _ in range(12):  # hand leaves, keys rest on the table
        seq.append((t, [det("keys", keys)], [hand_at([900, 100, 1000, 200])]))
        t += 0.1
    events, _ = run(seq)
    kinds = [e[1] for e in events]
    assert kinds == ["picked_up", "put_down"], events


def test_hand_only_mode_ignores_untouched_items():
    seq = [(i * 0.1, [det("wallet", [100, 100, 200, 200])], []) for i in range(40)]
    events, _ = run(seq)
    assert events == []


def test_full_scene_mode_reports_seen():
    seq = [(i * 0.1, [det("wallet", [100, 100, 200, 200])], []) for i in range(5)]
    events, _ = run(seq, InteractionConfig(hand_only=False, seen_interval_seconds=30))
    assert [e[1] for e in events] == ["seen"]


def test_carried_away_when_item_and_hand_leave():
    seq, t = [], 0.0
    for _ in range(6):
        seq.append((t, [det("keys", [400, 400, 440, 440])], [hand_at([380, 380, 470, 470])]))
        t += 0.1
    for _ in range(40):  # both disappear
        seq.append((t, [], []))
        t += 0.1
    events, _ = run(seq)
    assert [e[1] for e in events] == ["picked_up", "carried_away"], events


def test_occluded_in_fist_is_not_reported_as_gone():
    seq, t = [], 0.0
    for _ in range(6):
        seq.append((t, [det("keys", [400, 400, 440, 440])], [hand_at([380, 380, 470, 470])]))
        t += 0.1
    for _ in range(30):  # keys hidden in the hand for 3 s, hand still visible
        seq.append((t, [], [hand_at([380, 380, 470, 470])]))
        t += 0.1
    for _ in range(4):  # keys visible in hand again
        seq.append((t, [det("keys", [600, 400, 640, 440])], [hand_at([580, 380, 670, 470])]))
        t += 0.1
    for _ in range(12):  # put down on the right
        seq.append((t, [det("keys", [600, 400, 640, 440])], [hand_at([1000, 100, 1100, 200])]))
        t += 0.1
    events, _ = run(seq)
    assert [e[1] for e in events] == ["picked_up", "put_down"], events


def test_near_hand_large_item_held_by_small_hand():
    cfg = InteractionConfig()
    phone = [100, 100, 400, 700]
    hand = Hand([80, 400, 220, 560], 0.8, landmarks=None, source="detector")
    assert near_hand(phone, [hand], cfg, W, H)[0]
    far = Hand([900, 100, 1000, 200], 0.8, landmarks=None, source="detector")
    assert not near_hand(phone, [far], cfg, W, H)[0]


# ---------------------------------------------------------------- location
def test_location_on_table_and_fallback():
    table = Detection("table", "anchor", 0.8, [200, 300, 1000, 700], display="table")
    sofa = Detection("sofa", "anchor", 0.8, [0, 300, 180, 700], display="sofa")
    loc = describe_location([400, 380, 460, 420], [table, sofa], W, H)
    assert loc.anchor == "table" and loc.relation == "on" and loc.description == "on the table"
    loc = describe_location([1150, 50, 1200, 90], [table], W, H)
    assert loc.anchor is None and "top right" in loc.description
    loc = describe_location([182, 250, 196, 262], [sofa], W, H)
    assert loc.relation == "near"


# ---------------------------------------------------------------- sinks
def _event(**kw):
    base = dict(label="keys", confidence=0.8, bbox=[1, 2, 3, 4], frame_width=640, frame_height=480)
    base.update(kw)
    return DetectionEvent(**base)


def test_jsonl_sink_writes_images_separately(tmp_path):
    import base64

    s = JsonlSink(tmp_path / "events.jsonl")
    s.emit(_event(crop_jpeg_b64=base64.b64encode(b"\xff\xd8fakejpeg").decode()))
    line = json.loads((tmp_path / "events.jsonl").read_text().strip())
    assert "crop_jpeg_b64" not in line and line["crop_file"].endswith("_crop.jpg")
    assert (tmp_path / line["crop_file"]).read_bytes() == b"\xff\xd8fakejpeg"


def test_http_sink_retries_until_server_accepts():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(201, json={"ok": True})

    sink = HttpSink("http://memory/events", client=httpx.Client(transport=httpx.MockTransport(handler)))
    import findora_vision.sinks as sinks_mod

    sink._stop.wait = lambda t: False  # no real back-off sleeping in tests
    sink.emit(_event())
    assert sink.flush(5.0)
    import time

    for _ in range(100):
        if sink.sent:
            break
        time.sleep(0.02)
    sink.close()
    assert sink.sent == 1 and calls["n"] == 3
    assert sinks_mod  # module import sanity


def test_http_sink_drops_rejected_events():
    sink = HttpSink("http://memory/events", client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(422, text="bad"))))
    sink.emit(_event())
    import time

    for _ in range(100):
        if sink.sent:
            break
        time.sleep(0.02)
    sink.close()
    assert sink.dropped == 1


def test_multisink_isolates_failures(tmp_path):
    class Boom(JsonlSink):
        def emit(self, event):
            raise RuntimeError("boom")

    ok = JsonlSink(tmp_path / "ok.jsonl")
    MultiSink([Boom(tmp_path / "x.jsonl"), ok]).emit(_event())
    assert ok.written == 1


def test_contract_validation():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _event(bbox=[10, 10, 5, 5])
    with pytest.raises(ValidationError):
        _event(confidence=1.5)
    e = _event(label="  Keys ")
    assert e.label == "keys" and e.timestamp.tzinfo is not None


def test_dominant_color_name():
    from findora_vision.pipeline import _dominant_color_name

    blue_img = np.full((80, 80, 3), (210, 80, 20), dtype=np.uint8)  # BGR blue
    red_img = np.full((80, 80, 3), (20, 25, 220), dtype=np.uint8)    # BGR red
    black_img = np.full((80, 80, 3), (12, 12, 12), dtype=np.uint8)
    assert _dominant_color_name(blue_img, [0, 0, 80, 80]) == "blue"
    assert _dominant_color_name(red_img, [0, 0, 80, 80]) == "red"
    assert _dominant_color_name(black_img, [0, 0, 80, 80]) == "black"


def test_pov_sharpness_and_covered_lens():
    import cv2
    from findora_vision.pipeline import _frame_sharpness, _is_lens_blocked

    dark = np.zeros((120, 160, 3), dtype=np.uint8)
    assert _is_lens_blocked(dark) is True

    textured = np.full((120, 160, 3), 120, dtype=np.uint8)
    textured[30:90, 40:120] = 240
    assert _is_lens_blocked(textured) is False
    blurred = cv2.GaussianBlur(textured, (15, 15), 5.0)
    assert _frame_sharpness(textured) > _frame_sharpness(blurred)
