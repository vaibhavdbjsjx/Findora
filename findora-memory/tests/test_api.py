"""REST API tests (FastAPI TestClient)."""

import json

from conftest import event, jpeg


def post(client, ev, **kw):
    return client.post("/memory/events", content=ev.model_dump_json(), headers={"Content-Type": "application/json", **kw.get("headers", {})})


def test_health_and_dashboard(client):
    assert client.get("/memory/health").json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "Findora Memory" in r.text


def test_post_event_and_read_back(client):
    ev = event(minutes_ago=0)
    r = post(client, ev)
    assert r.status_code == 201 and r.json()["status"] == "created"
    assert post(client, ev).json()["status"] == "duplicate"
    items = client.get("/memory/items").json()["items"]
    assert items[0]["label"] == "keys" and items[0]["assessment"]["status"] == "likely_there"
    last = client.get("/memory/items/keys/last-seen").json()
    assert last["where_text"] == "on the table in the Living Room"
    img = client.get(last["snapshot_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg" and img.content[:2] == b"\xff\xd8"


def test_validation_errors(client):
    bad = event().model_dump(mode="json")
    bad["confidence"] = 7
    assert client.post("/memory/events", json=bad).status_code == 422
    bad = event().model_dump(mode="json")
    bad["snapshot_jpeg_b64"] = "aGVsbG8="  # base64 of "hello" - not an image
    assert client.post("/memory/events", json=bad).status_code == 422


def test_unknown_item_404(client):
    assert client.get("/memory/items/keys/last-seen").status_code == 404
    assert client.get("/memory/items/keys").status_code == 404


def test_multipart_upload(client):
    ev = event(images=False)
    r = client.post(
        "/memory/events/upload",
        data={"event": ev.model_dump_json()},
        files={"snapshot": ("s.jpg", jpeg(), "image/jpeg"), "crop": ("c.jpg", jpeg(50, 50), "image/jpeg")},
    )
    assert r.status_code == 201, r.text
    s = client.get(f"/memory/sightings/{r.json()['sighting_id']}").json()
    assert s["snapshot_url"] and s["crop_url"] and s["thumb_url"]
    assert client.post("/memory/events/upload", data={"event": "{not json"}).status_code == 422


def test_batch_history_filters_search(client):
    evs = [event("keys", "put_down", 30), event("wallet", "put_down", 20, anchor="desk", camera_id="cam-2", camera_name="Bedroom"), event("keys", "picked_up", 10, anchor=None)]
    r = client.post("/memory/events/batch", content=json.dumps([json.loads(e.model_dump_json()) for e in evs]), headers={"Content-Type": "application/json"})
    assert r.status_code == 201 and [x["status"] for x in r.json()["results"]] == ["created"] * 3
    assert client.get("/memory/sightings").json()["total"] == 3
    assert client.get("/memory/sightings?label=keys").json()["total"] == 2
    assert client.get("/memory/sightings?event_type=put_down").json()["total"] == 2
    assert client.get("/memory/sightings?camera=cam-2").json()["total"] == 1
    assert client.get("/memory/sightings?camera=bedroom").json()["total"] == 1
    assert client.get("/memory/sightings?event_type=bogus").status_code == 422
    assert client.get("/memory/items/keys/history?limit=1").json()["total"] == 2
    res = client.get("/memory/search?q=desk").json()
    assert [x["label"] for x in res["results"]] == ["wallet"]
    assert client.get("/memory/search?q=keyz").json()["matched_items"] == ["keys"]
    cams = client.get("/memory/cameras").json()["cameras"]
    assert {c["name"] for c in cams} == {"Living Room", "Bedroom"}


def test_ask_endpoints(client):
    post(client, event("keys", "put_down", 5))
    a = client.post("/memory/ask", json={"question": "Where are my keys?"}).json()
    assert "on the table" in a["answer"] and a["evidence"]
    assert client.get("/memory/ask", params={"q": "where are my keys"}).json()["intent"] == "where"
    assert client.post("/memory/ask", json={"question": ""}).status_code == 422


def test_user_header_isolation(client):
    post(client, event(user="default"), headers={"X-User-Id": "alice"})
    assert client.get("/memory/items", headers={"X-User-Id": "alice"}).json()["items"]
    assert client.get("/memory/items", headers={"X-User-Id": "bob"}).json()["items"] == []


def test_delete_and_forget(client):
    r = post(client, event("keys", "put_down", 5)).json()
    post(client, event("wallet", "put_down", 4, anchor="desk"))
    assert client.delete(f"/memory/sightings/{r['sighting_id']}").json() == {"deleted": r["sighting_id"]}
    assert client.get(f"/memory/sightings/{r['sighting_id']}").status_code == 404
    assert client.delete("/memory/items/wallet").json() == {"deleted_sightings": 1}
    assert client.delete("/memory/items/wallet").status_code == 404


def test_export_and_stats(client):
    post(client, event("keys", "put_down", 5))
    csv = client.get("/memory/export.csv")
    assert csv.status_code == 200 and csv.text.splitlines()[0].startswith("id,item,event,where")
    assert len(client.get("/memory/export.json").json()["memories"]) == 1
    st = client.get("/memory/stats").json()
    assert st["memories"] == 1 and st["items"] == 1


def test_api_key_protects_writes(svc, client):
    svc.settings.api_key = "s3cret"
    ev = event()
    assert post(client, ev).status_code == 401
    assert post(client, ev, headers={"X-API-Key": "s3cret"}).status_code == 201
    assert client.get("/memory/items").status_code == 200  # reads stay open
    assert client.delete("/memory/items/keys").status_code == 401


def test_media_path_traversal_blocked(client):
    assert client.get("/memory/media/../../etc/passwd").status_code in (400, 404)
    assert client.get("/memory/media/%2e%2e/%2e%2e/test.db").status_code in (400, 404)
