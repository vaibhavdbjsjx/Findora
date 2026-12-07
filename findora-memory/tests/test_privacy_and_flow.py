"""Privacy (encryption, retention) and a full system flow with the demo data."""

import os
import time
from datetime import timedelta

from conftest import NOW, event
from findora_memory.config import Settings
from findora_memory.service import MemoryService
from findora_memory.timeutil import utcnow


def test_encryption_at_rest(tmp_path):
    s = MemoryService(Settings(db_url=f"sqlite:///{tmp_path / 'e.db'}", media_dir=tmp_path / "media", encrypt_media=True, timezone="UTC"))
    sid = s.ingest(event())["sighting_id"]
    rel = s.get_sighting("default", sid)["snapshot_url"].split("/media/")[1]
    assert rel.endswith(".enc")
    raw = s.media.resolve(rel).read_bytes()
    assert not raw.startswith(b"\xff\xd8"), "file on disk must not be a readable JPEG"
    assert s.media.load(rel).startswith(b"\xff\xd8"), "API must serve the decrypted JPEG"
    assert (tmp_path / "media.key").exists()
    # A new service instance with the same key file can still read old photos
    s2 = MemoryService(Settings(db_url=f"sqlite:///{tmp_path / 'e.db'}", media_dir=tmp_path / "media", encrypt_media=True, timezone="UTC"))
    assert s2.media.load(rel).startswith(b"\xff\xd8")


def test_retention_keeps_newest_photos_and_text(svc):
    now = utcnow()
    for i in range(6):  # 6 old put-downs of the keys, at different places so they are not merged
        svc.ingest(event("keys", "put_down", 0, anchor=["table", "desk", "sofa", "bed", "shelf", "chair"][i], now=now - timedelta(days=60 - i)))
    res = svc.cleanup(retention_days=30, keep_min_per_item=2)
    assert res["images_removed_from_sightings"] == 4
    rows, total = svc.history("default", "keys", limit=10)
    assert total == 6, "text memories are kept"
    with_photos = [r for r in rows if r["snapshot_url"]]
    assert len(with_photos) == 2 and with_photos[0]["id"] == rows[0]["id"]


def test_orphan_files_are_removed(svc):
    svc.ingest(event())
    orphan = svc.media.root / "2020" / "01" / "01" / "orphan_snapshot.jpg"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"x")
    old = time.time() - 7200
    os.utime(orphan, (old, old))
    assert svc.cleanup(retention_days=365)["orphan_files_removed"] == 1
    assert not orphan.exists()
    assert svc.list_items()[0]["last_sighting"]["snapshot_url"], "referenced photos stay"


def test_forget_item_deletes_photos(svc):
    sid = svc.ingest(event())["sighting_id"]
    rel = svc.get_sighting("default", sid)["snapshot_url"].split("/media/")[1]
    assert svc.forget_item("default", "keys") == 1
    assert not svc.media.resolve(rel).exists()
    assert svc.list_items() == []


def test_demo_seed_full_flow(svc):
    from findora_memory.seed import seed_demo

    counts = seed_demo(svc)
    assert counts["created"] >= 12 and counts["merged"] >= 1
    assert seed_demo(svc)["duplicate"] == counts["created"] + counts["merged"], "seeding twice is idempotent"
    a = svc.ask("default", "Where did I leave my keys?")
    assert "on the table in the Living Room" in a["answer"]
    assert svc.ask("default", "did I take my wallet with me")["answer"].startswith("Yes")
    assert "sofa" in svc.ask("default", "where's my phone")["answer"]
    st = svc.stats()
    assert st["items"] == 3 and st["cameras"] == 2
    # reset wipes everything for that user
    seed_demo(svc, reset=True)
    assert svc.stats()["items"] == 3


_ = NOW
