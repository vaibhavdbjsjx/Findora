"""Storing detection events: idempotency, merging rules, images."""

import pytest
from PIL import Image
import io

from conftest import event, jpeg, b64
from findora_memory.media import MediaError


def test_create_and_duplicate_event_id(svc):
    ev = event()
    r1 = svc.ingest(ev)
    r2 = svc.ingest(ev)
    assert r1["status"] == "created" and r2["status"] == "duplicate"
    assert r1["sighting_id"] == r2["sighting_id"]
    assert svc.stats()["memories"] == 1


def test_seen_events_at_same_place_are_merged(svc):
    svc.ingest(event(kind="put_down", minutes_ago=5))
    r = svc.ingest(event(kind="seen", minutes_ago=4))
    r2 = svc.ingest(event(kind="seen", minutes_ago=3))
    assert r["status"] == r2["status"] == "merged"
    rows, total = svc.history("default", "keys")
    assert total == 1 and rows[0]["observations"] == 3


def test_no_merge_when_place_changes(svc):
    svc.ingest(event(kind="seen", minutes_ago=5, anchor="table"))
    r = svc.ingest(event(kind="seen", minutes_ago=4, anchor="sofa"))
    assert r["status"] == "created"


def test_no_merge_in_another_room(svc):
    svc.ingest(event(kind="seen", minutes_ago=5, camera_id="cam-1"))
    r = svc.ingest(event(kind="seen", minutes_ago=4, camera_id="cam-2", camera_name="Bedroom"))
    assert r["status"] == "created"


def test_no_merge_after_window(svc):
    svc.ingest(event(kind="seen", minutes_ago=30))
    r = svc.ingest(event(kind="seen", minutes_ago=1))
    assert r["status"] == "created"


def test_key_moments_are_never_merged_into_seen(svc):
    svc.ingest(event(kind="seen", minutes_ago=3))
    assert svc.ingest(event(kind="put_down", minutes_ago=2))["status"] == "created"
    assert svc.ingest(event(kind="picked_up", minutes_ago=1, anchor=None))["status"] == "created"


def test_burst_of_same_moment_is_merged(svc):
    svc.ingest(event(kind="put_down", minutes_ago=1.0))
    r = svc.ingest(event(kind="put_down", minutes_ago=0.95))
    assert r["status"] == "merged"


def test_images_are_stored_thumbnailed_and_metadata_stripped(svc):
    ev = event(snapshot_jpeg_b64=b64(jpeg(1600, 1200, exif=True)))
    sid = svc.ingest(ev)["sighting_id"]
    s = svc.get_sighting("default", sid)
    prefix = svc.settings.url_prefix + "/media/"
    snap = svc.media.load(s["snapshot_url"][len(prefix):])
    thumb = svc.media.load(s["thumb_url"][len(prefix):])
    img = Image.open(io.BytesIO(snap))
    assert img.format == "JPEG" and max(img.size) <= 1280
    assert not img.getexif().get(0x010F), "camera metadata must be stripped"
    assert max(Image.open(io.BytesIO(thumb)).size) <= 320


def test_sharper_photo_replaces_old_one_on_merge(svc):
    r1 = svc.ingest(event(kind="seen", minutes_ago=2, conf=0.4))
    old = svc.get_sighting("default", r1["sighting_id"])["snapshot_url"].split("/media/")[1]
    svc.ingest(event(kind="seen", minutes_ago=1, conf=0.9))
    new = svc.get_sighting("default", r1["sighting_id"])
    assert new["confidence"] == 0.9
    assert new["snapshot_url"].split("/media/")[1] != old
    assert not svc.media.resolve(old).exists(), "replaced photo must be deleted"


def test_invalid_image_is_rejected(svc):
    with pytest.raises(MediaError):
        svc.ingest(event(snapshot_jpeg_b64=b64(b"definitely not a jpeg")))
    with pytest.raises(MediaError):
        svc.ingest(event(crop_jpeg_b64="%%%not-base64%%%"))


def test_event_without_images_is_fine(svc):
    r = svc.ingest(event(images=False))
    s = svc.get_sighting("default", r["sighting_id"])
    assert s["snapshot_url"] is None and s["where_text"] == "on the table in the Living Room"


def test_custom_labels_work(svc):
    svc.ingest(event(label="id_card", display_name="ID Card"))
    items = svc.list_items()
    assert items[0]["label"] == "id_card" and items[0]["display_name"] == "ID Card"


def test_users_are_isolated(svc):
    svc.ingest(event(user="alice"))
    svc.ingest(event(user="bob", label="wallet"))
    assert [i["label"] for i in svc.list_items("alice")] == ["keys"]
    assert [i["label"] for i in svc.list_items("bob")] == ["wallet"]
    assert svc.last_seen("alice", "wallet") is None


def test_out_of_order_events_keep_latest_correct(svc):
    svc.ingest(event(kind="put_down", minutes_ago=1, anchor="desk"))
    svc.ingest(event(kind="put_down", minutes_ago=30, anchor="table"))
    last = svc.last_seen("default", "keys")
    assert last["location"]["anchor"] == "desk"


def test_camera_rename_is_tracked(svc):
    svc.ingest(event(camera_name="Hall"))
    svc.ingest(event(kind="picked_up", camera_name="Entrance Hall", minutes_ago=-1, anchor=None))
    assert [c["name"] for c in svc.cameras()] == ["Entrance Hall"]
