"""Real-world live conditions: cheap webcam frames, Medium model on CPU, wearable camera, score overlay."""

import cv2
import numpy as np
import pytest

from conftest import ROOT, SAMPLES, has_models
from findora_vision.config import VisionConfig
from findora_vision.hands import Hand

needs_models = pytest.mark.skipif(not has_models(), reason="model files not present")


def webcam_frame(path):
    """Simulate a cheap laptop webcam: 640x480, soft focus, darker, heavy JPEG compression."""
    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    s = min(640 / w, 480 / h)
    im = cv2.resize(im, (int(w * s), int(h * s)))
    c = np.zeros((480, 640, 3), np.uint8)
    y, x = (480 - im.shape[0]) // 2, (640 - im.shape[1]) // 2
    c[y : y + im.shape[0], x : x + im.shape[1]] = im
    c = cv2.convertScaleAbs(cv2.GaussianBlur(c, (5, 5), 1.2), alpha=0.8, beta=0)
    ok, b = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 50])
    return cv2.imdecode(b, cv2.IMREAD_COLOR)


def medium_cpu_cfg():
    cfg = VisionConfig.load()
    cfg.memory.enabled = False
    cfg.model.path = "models/findora-yoloe26m.onnx"  # what a slower laptop runs live
    cfg.model.providers = "cpu"
    return cfg


@needs_models
@pytest.mark.parametrize("photo,label", [("hand_with_wallet.jpg", "wallet"), ("hand_holding_keys.jpg", "keys"), ("hand_holding_phone.jpg", "phone")])
def test_items_in_hand_are_shown_live_on_webcam_quality(photo, label):
    from findora_vision.pipeline import FindoraPipeline

    p = FindoraPipeline(medium_cpu_cfg())
    img = webcam_frame(SAMPLES / photo)
    events, items = [], []
    for i in range(12):
        r = p.process(img, 1000 + i * 0.25, emit=False)
        events += [e.event_type for e in r.events if (e.category or e.label) == label]
        items = [it for it in r.items if it.label == label]
    p.close()
    assert items and items[0].status == "in_hand", f"{label} not shown live"
    assert "picked_up" in events


@needs_models
def test_large_model_refines_around_hands_when_live_runs_medium():
    from findora_vision.pipeline import FindoraPipeline

    p = FindoraPipeline(medium_cpu_cfg())
    assert p.refine_detector is not None and "26l" in p.refine_detector.model_path.name
    r = p.process(webcam_frame(SAMPLES / "hand_with_wallet.jpg"), 1000.0, emit=False)
    assert r.zoom_passes >= 1, "the Large model should re-check the hand area"
    p.close()


@needs_models
def test_score_overlay_lists_candidates():
    from findora_vision.draw import render
    from findora_vision.pipeline import FindoraPipeline

    p = FindoraPipeline(medium_cpu_cfg())
    try:
        img = cv2.resize(cv2.imread(str(SAMPLES / "keys_on_table.jpg")), (640, 480))
        r = p.process(img, 1000.0, emit=False)
        assert p.candidates and all(c.kind == "target" for c in p.candidates), "weak keys must appear in the score overlay"
        out = render(img, r, None, (), candidates=p.candidates)
        assert out.shape == img.shape
    finally:
        p.close()


def test_wearable_mode_keeps_only_own_hands():
    from findora_vision.pipeline import FindoraPipeline

    class Dummy:
        model_path = ROOT / "x.onnx"

        def labels_of_kind(self, k):
            return []

    cfg = VisionConfig.load()
    cfg.interaction.wearable = True
    cfg.detection.refine_with_large = False
    cfg.my_items.enabled = False
    p = FindoraPipeline.__new__(FindoraPipeline)
    p.cfg = cfg
    own = Hand([500, 520, 760, 720], 0.9)  # big, entering from the bottom
    other = Hand([100, 120, 160, 180], 0.9)  # someone else's hand across the room
    assert p.own_hands([own, other], 1280, 720) == [own]
    cfg.interaction.wearable = False
    assert p.own_hands([own, other], 1280, 720) == [own, other]
    _ = Dummy


@needs_models
def test_item_just_held_stays_under_close_inspection():
    """After a pick-up the item's own region is re-checked (with the Large model when live runs Medium),
    so weak detections of keys on a table after put-down are not lost."""
    from findora_vision.pipeline import FindoraPipeline

    p = FindoraPipeline(medium_cpu_cfg())
    try:
        img = webcam_frame(SAMPLES / "hand_holding_keys.jpg")
        for i in range(8):
            p.process(img, 1000 + i * 0.25, emit=False)
        boxes = p._focus_boxes(1002.0)
        assert boxes, "the held keys must be a focus region"
    finally:
        p.close()
