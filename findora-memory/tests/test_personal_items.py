"""Personal items (Car key vs House key), named zones and database upgrades."""

import sqlite3

import pytest

from conftest import NOW, event
from findora_memory.config import Settings
from findora_memory.service import MemoryService


@pytest.fixture()
def keys_day(svc):
    svc.ingest(event("car_key", "put_down", 50, anchor="table", display_name="Car key", category="keys"))
    svc.ingest(event("house_key", "put_down", 20, anchor="key hook", display_name="House key", category="keys"))
    svc.ingest(event("dads_wallet", "carried_away", 90, anchor=None, display_name="Dad's wallet", category="wallet"))
    svc.ingest(event("wallet", "put_down", 10, anchor="desk", camera_id="cam-2", camera_name="Bedroom"))
    return svc


def ask(svc, q):
    return svc.ask("default", q, now=NOW)


def test_personal_items_are_stored_with_category_and_name(keys_day):
    items = {i["label"]: i for i in keys_day.list_items()}
    assert items["car_key"]["display_name"] == "Car key" and items["car_key"]["category"] == "keys"
    assert items["car_key"]["last_sighting"]["category"] == "keys"
    assert items["wallet"]["category"] == "wallet"


def test_where_is_my_car_key_only_answers_for_that_key(keys_day):
    a = ask(keys_day, "where is my car key?")
    assert a["items"] == ["car_key"]
    assert "car key" in a["answer"] and "on the table" in a["answer"] and "house key" not in a["answer"]


def test_where_are_my_keys_lists_every_registered_key(keys_day):
    a = ask(keys_day, "where are my keys")
    assert set(a["items"]) == {"car_key", "house_key"}
    assert "car key" in a["answer"] and "house key" in a["answer"] and "on the key hook" in a["answer"]


def test_possessive_personal_names(keys_day):
    a = ask(keys_day, "did I take dad's wallet?")
    assert a["items"] == ["dads_wallet"] and a["answer"].startswith("Yes")
    # the generic wallet is still answered separately
    assert "desk" in ask(keys_day, "where is the wallet in the bedroom")["answer"]


def test_named_zone_questions(keys_day):
    a = ask(keys_day, "what's on the key hook?")
    assert a["intent"] == "what_place" and "house key" in a["answer"]


def test_unregistered_car_key_falls_back_to_keys(svc):
    svc.ingest(event("keys", "put_down", 5))
    a = ask(svc, "where is my car key")
    assert a["items"] == ["keys"] and "on the table" in a["answer"]


def test_personal_item_rename_is_kept(svc):
    svc.ingest(event("car_key", "seen", 5, display_name="Car key", category="keys"))
    svc.ingest(event("car_key", "put_down", 1, display_name="Car key (Honda)", category="keys", anchor="desk"))
    assert svc.list_items()[0]["display_name"] == "Car key (Honda)"


def test_old_database_is_upgraded_in_place(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE items (id INTEGER PRIMARY KEY, user_id VARCHAR(64), label VARCHAR(64), display_name VARCHAR(64),
                            icon VARCHAR(16), created_at DATETIME, last_seen_at DATETIME, sightings_count INTEGER);
        INSERT INTO items (user_id, label, display_name, icon, created_at, sightings_count) VALUES ('default', 'keys', 'Keys', '', '2026-11-01 10:00:00', 0);
        """
    )
    con.commit()
    con.close()
    svc = MemoryService(Settings(db_url=f"sqlite:///{db}", media_dir=tmp_path / "media", timezone="UTC"))
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(items)")}
    assert "category" in cols
    assert svc.list_items()[0]["label"] == "keys", "old data survives the upgrade"
    svc.ingest(event("keys", "put_down", 1))
    assert svc.list_items()[0]["category"] == "keys"


def test_api_exposes_category(client):
    ev = event("car_key", "put_down", 3, display_name="Car key", category="keys")
    assert client.post("/memory/events", content=ev.model_dump_json(), headers={"Content-Type": "application/json"}).status_code == 201
    item = client.get("/memory/items").json()["items"][0]
    assert item["category"] == "keys" and item["display_name"] == "Car key" and item["icon"] == "🔑"
    assert client.get("/memory/ask", params={"q": "where are my keys"}).json()["items"] == ["car_key"]
