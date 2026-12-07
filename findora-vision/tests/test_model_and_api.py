"""Integration tests with the real ONNX model, MediaPipe hands and the FastAPI service."""

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import SAMPLES, has_models

pytestmark = pytest.mark.skipif(not has_models(), reason="model files not present")


@pytest.fixture(scope="module")
def service():
    from findora_vision.api import VisionService
    from findora_vision.config import VisionConfig
    from findora_vision.sinks import MultiSink

    cfg = VisionConfig.load()
    cfg.memory.enabled = False
    svc = VisionService(cfg, sink=MultiSink([]))
    yield svc
    svc.close()


@pytest.fixture(scope="module")
def client(service):
    from findora_vision.api import create_app

    app = create_app(service.cfg, service=service)
    with TestClient(app) as c:
        yield c


def _labels(res):
    return {i.label for i in res.items}


def test_wallet_in_hand_is_detected(service):
    img = cv2.imread(str(SAMPLES / "hand_with_wallet.jpg"))
    res = service.image_pipeline().detect_image(img, emit=False)
    wallet = [i for i in res.items if i.label == "wallet"]
    assert wallet and wallet[0].near_hand and wallet[0].confidence > 0.4
    assert res.hands, "hand should be found"


def test_keys_found_on_table_and_described(service):
    img = cv2.imread(str(SAMPLES / "keys_on_table.jpg"))
    res = service.image_pipeline().detect_image(img, emit=False)
    assert "keys" in _labels(res)
    assert all(not i.near_hand for i in res.items)


def test_keys_in_palm(service):
    img = cv2.imread(str(SAMPLES / "hand_holding_keys.jpg"))
    res = service.image_pipeline().detect_image(img, emit=False)
    assert any(i.label == "keys" and i.near_hand for i in res.items)


def test_phone_in_hand(service):
    img = cv2.imread(str(SAMPLES / "hand_holding_phone.jpg"))
    res = service.image_pipeline().detect_image(img, emit=False)
    assert any(i.label == "phone" and i.near_hand for i in res.items)


def test_events_carry_privacy_safe_images(service):
    img = cv2.imread(str(SAMPLES / "hand_with_wallet.jpg"))
    res = service.image_pipeline().detect_image(img, emit=False, hand_only=True)
    assert res.events and res.events[0].label == "wallet"
    ev = res.events[0]
    for b64 in (ev.snapshot_jpeg_b64, ev.crop_jpeg_b64):
        arr = np.frombuffer(base64.b64decode(b64), np.uint8)
        assert cv2.imdecode(arr, cv2.IMREAD_COLOR) is not None
    assert ev.location.description


def test_api_health_info(client):
    r = client.get("/vision/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    info = client.get("/vision/info").json()
    labels = {c["label"] for c in info["detector"]["classes"]}
    assert {"keys", "wallet", "hand"} <= labels


def test_api_detect_upload(client):
    with open(SAMPLES / "hand_with_wallet.jpg", "rb") as f:
        r = client.post("/vision/detect", files={"file": ("w.jpg", f, "image/jpeg")}, data={"camera_name": "Bedroom"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert any(i["label"] == "wallet" for i in d["items"])
    assert d["annotated_jpeg_b64"]


def test_api_detect_rejects_garbage(client):
    r = client.post("/vision/detect", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_api_websocket_stream(client):
    img = cv2.imread(str(SAMPLES / "hand_with_wallet.jpg"))
    ok, buf = cv2.imencode(".jpg", img)
    with client.websocket_connect("/vision/ws?camera_name=Desk&hand_only=true") as ws:
        ws.send_text('{"type":"config","hand_only":true}')
        assert ws.receive_json()["type"] == "config_ok"
        for _ in range(4):
            ws.send_bytes(buf.tobytes())
            msg = ws.receive_json()
            assert msg["type"] == "result"
        assert any(i["label"] == "wallet" for i in msg["items"])
        ws.send_bytes(b"garbage")
        assert ws.receive_json()["type"] == "error"


def test_console_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Findora" in r.text
