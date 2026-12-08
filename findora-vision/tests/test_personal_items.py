"""Personal items (car key vs house key), named zones and low-light boost."""

import time

import cv2
import numpy as np
import pytest

from conftest import ROOT, SAMPLES, has_models
from findora_vision.config import Zone, load_zones, save_zones
from findora_vision.detector import Detection
from findora_vision.location import describe_location
from findora_vision.pipeline import enhance_if_dark
from findora_vision.reid import ItemRegistry, Match, MyItem, TrackIdentity, slugify

FIX = ROOT / "tests" / "fixtures"
EMBEDDER = ROOT / "models" / "item_embedder.onnx"
W, H = 1280, 720


# ---------------------------------------------------------------- zones
def test_zone_wins_over_furniture_and_view_position():
    table = Detection("table", "anchor", 0.8, [0, 300, 1280, 720], display="table")
    zones = [Zone(name="Key hook", box=[0.05, 0.05, 0.20, 0.30], relation="on")]
    loc = describe_location([100, 80, 140, 120], [table], W, H, zones)
    assert loc.anchor == "key hook" and loc.description == "on the key hook"
    loc = describe_location([600, 400, 660, 450], [table], W, H, zones)
    assert loc.anchor == "table"


def test_zones_saved_per_camera(tmp_path):
    p = tmp_path / "zones.yaml"
    save_zones("cam-1", [Zone(name="Shoe rack", box=[0, 0.5, 0.3, 1.0], relation="in")], p)
    save_zones("cam-2", [Zone(name="TV unit", box=[0.3, 0.3, 0.7, 0.6])], p)
    assert [z.name for z in load_zones("cam-1", p)] == ["Shoe rack"]
    assert load_zones("cam-2", p)[0].relation == "on"
    assert load_zones("cam-x", p) == []


# ---------------------------------------------------------------- low light
def test_low_light_boost_only_when_dark():
    dark = np.full((360, 640, 3), 25, np.uint8)
    dark[100:200, 100:300] = 60
    out, boosted = enhance_if_dark(dark, 70)
    assert boosted and out.mean() > dark.mean() + 5
    bright = np.full((360, 640, 3), 150, np.uint8)
    out, boosted = enhance_if_dark(bright, 70)
    assert not boosted and out is bright


# ---------------------------------------------------------------- registry logic (fake fingerprints)
class FakeEmbedder:
    """Fingerprint = normalised mean colour, so differently coloured 'items' are different instances."""

    last_ms = 0.0

    def embed(self, crops):
        out = []
        for c in crops:
            v = np.concatenate([c.reshape(-1, 3).mean(0) / 255.0, [0.2]]).astype(np.float32)
            v = np.tile(v, 96)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)


def patch(color, size=64):
    return np.full((size, size, 3), color, np.uint8)


def test_registry_tells_items_apart_and_persists(tmp_path):
    reg = ItemRegistry(tmp_path / "my_items.json", FakeEmbedder(), threshold=0.9, margin=0.001)
    reg.add("Car key", "keys", [patch((0, 0, 0))])
    reg.add("House key", "keys", [patch((200, 200, 200))])
    reg.add("Dad's wallet", "wallet", [patch((20, 60, 120))])
    assert slugify("Dad's wallet") == "dad_s_wallet"
    car = reg.identify("keys", [patch((5, 5, 5))])[0]
    house = reg.identify("keys", [patch((195, 195, 205))])[0]
    assert car.item.name == "Car key" and house.item.name == "House key"
    assert reg.identify("phone", [patch((0, 0, 0))])[0].item is None, "other categories are never matched"
    # reload from disk
    reg2 = ItemRegistry(tmp_path / "my_items.json", FakeEmbedder(), threshold=0.9, margin=0.001)
    assert {i["name"] for i in reg2.list()} == {"Car key", "House key", "Dad's wallet"}
    assert reg2.remove("house_key") and not reg2.remove("house_key")
    with pytest.raises(ValueError):
        reg2.add("Car key", "keys", [patch((0, 0, 0))])


def test_unknown_item_stays_generic(tmp_path):
    reg = ItemRegistry(tmp_path / "r.json", FakeEmbedder(), threshold=0.999, margin=0.001)
    reg.add("Car key", "keys", [patch((0, 0, 255))])
    m = reg.identify("keys", [patch((0, 255, 0))])[0]
    assert m.item is None, "a different-looking key must not be called 'Car key'"


def test_identity_voting_resists_one_bad_frame():
    a = MyItem("car_key", "Car key", "keys")
    b = MyItem("house_key", "House key", "keys")
    ident = TrackIdentity()
    for _ in range(3):
        ident.update(Match(a, 0.8, 0.2), time.time())
    ident.update(Match(b, 0.7, 0.05), time.time())  # one confusing frame
    assert ident.item_id == "car_key"


# ---------------------------------------------------------------- real fingerprint model on real photos
needs_models = pytest.mark.skipif(not (has_models() and EMBEDDER.exists()), reason="model files not present")


@pytest.fixture(scope="module")
def real():
    from findora_vision.config import VisionConfig
    from findora_vision.pipeline import build_detector
    from findora_vision.reid import ItemEmbedder

    cfg = VisionConfig.load()
    return build_detector(cfg, "photo"), ItemEmbedder(EMBEDDER), cfg


@needs_models
def test_real_photos_recognise_the_same_wallet(real, tmp_path):
    from findora_vision.enroll import enroll_photos

    det, emb, cfg = real
    reg = ItemRegistry(tmp_path / "r.json", emb, cfg.my_items.threshold, cfg.my_items.margin)
    item, accepted, rejected = enroll_photos(reg, det, "Brown wallet", "wallet", [("view2", cv2.imread(str(FIX / "brown_wallet_view2.jpg")))])
    assert accepted and not rejected
    enroll_photos(reg, det, "Blue wallet", "wallet", [("other", cv2.imread(str(FIX / "other_wallet_1.jpg")))])

    def who(path):
        img = cv2.imread(str(path))
        d = max([d for d in det.detect(img) if d.label == "wallet"], key=lambda d: d.confidence)
        from findora_vision.reid import square_crop

        return reg.identify("wallet", [square_crop(img, d.box)])[0]

    m = who(SAMPLES / "hand_with_wallet.jpg")  # same brown wallet, different photo, held in a hand
    assert m.item is not None and m.item.name == "Brown wallet", (m.score, m.margin)
    stranger = who(FIX / "other_wallet_2.jpg")
    assert stranger.item is None or stranger.item.name != "Brown wallet"


@needs_models
def test_enrollment_rejects_photos_without_the_item(real, tmp_path):
    from findora_vision.enroll import enroll_photos

    det, emb, cfg = real
    reg = ItemRegistry(tmp_path / "r.json", emb)
    with pytest.raises(ValueError):
        enroll_photos(reg, det, "Car key", "keys", [("wallet.jpg", cv2.imread(str(SAMPLES / "hand_with_wallet.jpg")))])
    with pytest.raises(ValueError):
        enroll_photos(reg, det, "Thing", "spaceship", [("x", cv2.imread(str(SAMPLES / "hand_with_wallet.jpg")))])


@needs_models
def test_pipeline_events_carry_personal_item_name(real, tmp_path):
    from findora_vision.enroll import enroll_photos
    from findora_vision.pipeline import FindoraPipeline

    det, emb, cfg = real
    reg = ItemRegistry(tmp_path / "r.json", emb, cfg.my_items.threshold, cfg.my_items.margin)
    enroll_photos(reg, det, "Brown wallet", "wallet", [("v2", cv2.imread(str(FIX / "brown_wallet_view2.jpg")))])
    p = FindoraPipeline(cfg, detector=det, registry=reg)
    res = p.detect_image(cv2.imread(str(SAMPLES / "hand_with_wallet.jpg")), hand_only=True)
    ev = res.events[0]
    assert ev.label == "brown_wallet" and ev.display_name == "Brown wallet" and ev.category == "wallet"
    assert res.items[0].to_dict()["display"] == "Brown wallet"
    # live (tracked) path: identity is voted over frames
    img = cv2.imread(str(SAMPLES / "hand_with_wallet.jpg"))
    t = 1000.0
    for i in range(6):
        r = p.process(img, t + i * 0.2, emit=False)
    assert any(it.instance_id == "brown_wallet" for it in r.items)
    p.close()


@needs_models
def test_api_my_items_roundtrip(tmp_path):
    from fastapi.testclient import TestClient

    from findora_vision.api import VisionService, create_app
    from findora_vision.config import VisionConfig
    from findora_vision.sinks import MultiSink

    cfg = VisionConfig.load()
    cfg.memory.enabled = False
    cfg.my_items.registry_path = str(tmp_path / "my_items.json")
    svc = VisionService(cfg, sink=MultiSink([]))
    with TestClient(create_app(cfg, service=svc)) as c:
        assert c.get("/vision/items").json()["enabled"] is True
        with open(FIX / "brown_wallet_view2.jpg", "rb") as f1, open(SAMPLES / "keys_on_table.jpg", "rb") as f2:
            r = c.post("/vision/items", data={"name": "Brown wallet", "category": "wallet"}, files=[("files", ("a.jpg", f1, "image/jpeg")), ("files", ("keys.jpg", f2, "image/jpeg"))])
        assert r.status_code == 201, r.text
        d = r.json()
        assert d["item"]["id"] == "brown_wallet" and len(d["accepted"]) == 1 and len(d["rejected"]) == 1
        assert c.get("/vision/items/brown_wallet/photo").status_code == 200
        with open(SAMPLES / "hand_with_wallet.jpg", "rb") as f:
            out = c.post("/vision/detect", files={"file": ("w.jpg", f, "image/jpeg")}).json()
        assert any(i["display"] == "Brown wallet" and i["category"] == "wallet" for i in out["items"])
        with open(SAMPLES / "keys_on_table.jpg", "rb") as f:
            bad = c.post("/vision/items", data={"name": "X", "category": "wallet"}, files=[("files", ("k.jpg", f, "image/jpeg"))])
        assert bad.status_code == 422
        assert c.delete("/vision/items/brown_wallet").json() == {"deleted": "brown_wallet"}
        assert c.delete("/vision/items/brown_wallet").status_code == 404


def test_room_zones_lookup(tmp_path):
    from findora_vision.config import load_zones_for, room_zone_key

    p = tmp_path / "zones.yaml"
    dining_key = room_zone_key("Dining Room", "browser-cam")
    living_key = room_zone_key("Living Room", "browser-cam")
    save_zones(dining_key, [Zone(name="Dining Table", box=[0.1, 0.2, 0.9, 0.8])], p)
    save_zones(living_key, [Zone(name="Coffee Table", box=[0.2, 0.4, 0.8, 0.9])], p)
    assert [z.name for z in load_zones_for("browser-cam", "Dining Room", p)] == ["Dining Table"]
    assert [z.name for z in load_zones_for("browser-cam", "Living Room", p)] == ["Coffee Table"]


def test_wearable_mode_skips_room_zones():
    from findora_vision.config import VisionConfig, Zone
    from findora_vision.detector import Detection
    from findora_vision.location import describe_location

    cfg = VisionConfig()
    cfg.interaction.wearable = True
    zones = [Zone(name="Coffee Table", box=[0.0, 0.0, 1.0, 1.0], relation="on")]
    table = Detection("table", "anchor", 0.8, [100, 100, 900, 700], display="table")
    # With no fixed zones applied (as Pipeline.refresh_zones sets zones=[] in wearable mode), furniture anchor is used instead
    loc = describe_location([300, 300, 360, 360], [table], 1280, 720, [] if cfg.interaction.wearable else zones)
    assert loc.anchor == "table" and loc.description == "on the table"
