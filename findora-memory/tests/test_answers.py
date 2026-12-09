"""End-to-end question answering over a realistic day of memories."""

import pytest

from conftest import NOW, event


@pytest.fixture()
def day(svc):
    # Keys: picked up in the bedroom, put down on the living-room table 40 min ago.
    svc.ingest(event("keys", "picked_up", 120, anchor=None, camera_id="cam-bed", camera_name="Bedroom"))
    svc.ingest(event("keys", "put_down", 40, anchor="table"))
    svc.ingest(event("keys", "seen", 39, anchor="table"))
    # Wallet: on the desk yesterday, picked up and carried away this morning.
    svc.ingest(event("wallet", "put_down", 26 * 60, anchor="desk", camera_id="cam-bed", camera_name="Bedroom"))
    svc.ingest(event("wallet", "picked_up", 9 * 60, anchor="desk", camera_id="cam-bed", camera_name="Bedroom"))
    svc.ingest(event("wallet", "carried_away", 9 * 60 - 1, anchor=None, camera_id="cam-bed", camera_name="Bedroom"))
    # Phone: picked up 5 min ago and not seen put down.
    svc.ingest(event("phone", "picked_up", 5, anchor=None))
    return svc


def ask(svc, q):
    return svc.ask("default", q, now=NOW)


def test_where_put_down(day):
    a = ask(day, "Where did I leave my keys?")
    assert a["intent"] == "where"
    assert "on the table in the Living Room" in a["answer"] and "40 minutes ago" in a["answer"]
    assert "most likely still there" in a["answer"]
    assert a["evidence"][0]["snapshot_url"].startswith("/memory/media/")
    assert a["confidence"] >= 0.9


def test_where_carried_away(day):
    a = ask(day, "where is my wallet")
    assert "left the camera view in your hand" in a["answer"]


def test_where_in_hand(day):
    a = ask(day, "wheres my phone")
    assert "probably with you" in a["answer"]


def test_where_never_seen(day):
    a = ask(day, "where are my glasses")
    assert "haven't seen your glasses" in a["answer"]


def test_where_with_time_window_falls_back_to_last_known(day):
    a = ask(day, "where did I leave my wallet in the last hour")
    assert "didn't see your wallet" in a["answer"] and "The last time was" in a["answer"]


def test_when(day):
    a = ask(day, "when did I put my wallet down?")
    assert a["answer"].startswith("You put down your wallet yesterday at")
    assert "on the desk in the Bedroom" in a["answer"]


def test_did_take(day):
    assert ask(day, "did I take my wallet with me?")["answer"].startswith("Yes")
    assert ask(day, "do I have my keys")["answer"].startswith("Probably not")
    assert ask(day, "did I take my phone")["answer"].startswith("Probably —")


def test_count(day):
    a = ask(day, "how many times did I pick up my keys today")
    assert a["answer"] == "You picked up your keys 1 time today."


def test_history(day):
    a = ask(day, "show me everywhere my keys have been")
    assert a["intent"] == "history" and "2 memories" in a["answer"]
    assert len(a["evidence"]) == 2


def test_what_place(day):
    a = ask(day, "what's on the table?")
    assert "keys" in a["answer"] and "wallet" not in a["answer"]
    a = ask(day, "anything on the desk?")
    assert "Nothing is the desk right now" not in a["answer"]
    assert "Earlier I saw your wallet" in a["answer"]


def test_recent(day):
    a = ask(day, "what did I put down last")
    assert "The last thing you put down was your keys" in a["answer"]


def test_list_and_stats(day):
    assert "3 items" in ask(day, "what items do you track")["answer"]
    st = ask(day, "summary")["answer"]
    assert "memories" in st and "Merging repeated sightings saved" in st


def test_clarify_and_unknown(day):
    assert ask(day, "where did I leave it")["intent"] in ("unknown", "clarify")
    a = ask(day, "blah blah")
    assert a["suggestions"]


def test_empty_database(svc):
    a = svc.ask("default", "where are my keys", now=NOW)
    assert "haven't seen your keys" in a["answer"]
    assert "not tracking anything yet" in svc.ask("default", "what items do you track", now=NOW)["answer"]


def test_essentials_check_and_surface_hint(svc, day):
    a = ask(day, "Check my essentials")
    assert a["intent"] == "essentials"
    assert "Keys" in a["answer"] and "Wallet" in a["answer"]

    from conftest import event
    ev = event("keys", "put_down", minutes_ago=0, anchor="table", camera_name="Living Room", now=NOW)
    ev.extra = {"surface_hint": "near sofa"}
    svc.ingest(ev)
    latest = svc.last_seen("default", "keys")
    assert latest is not None and "on the table (near sofa) in the Living Room" == latest["where_text"]


def test_color_aware_where_query(svc):
    from datetime import timedelta
    from conftest import event

    ev_blue = event("bottle", "put_down", minutes_ago=20, anchor="desk", camera_id="cam-study", camera_name="Study", now=NOW)
    ev_blue.extra = {"color": "blue"}
    ev_black = event("bottle", "put_down", minutes_ago=2, anchor="table", camera_id="cam-living", camera_name="Living Room", now=NOW + timedelta(minutes=1))
    ev_black.extra = {"color": "black"}
    svc.ingest(ev_blue)
    svc.ingest(ev_black)

    a_blue = svc.ask("default", "Where is my blue bottle?", now=NOW + timedelta(minutes=2))
    assert "blue bottle" in a_blue["answer"].lower() and "study" in a_blue["answer"].lower()
    a_black = svc.ask("default", "Where is my black bottle?", now=NOW + timedelta(minutes=2))
    assert "black bottle" in a_black["answer"].lower() and "living room" in a_black["answer"].lower()


def test_home_journey_rooms_trails_and_anomalies(svc):
    from datetime import timedelta
    from conftest import event

    svc.ingest(event("keys", "put_down", minutes_ago=60, anchor="desk", camera_id="cam-study", camera_name="Study", now=NOW))
    svc.ingest(event("keys", "put_down", minutes_ago=30, anchor="desk", camera_id="cam-study", camera_name="Study", now=NOW + timedelta(minutes=1)))
    svc.ingest(event("keys", "put_down", minutes_ago=5, anchor="table", camera_id="cam-living", camera_name="Living Room", now=NOW + timedelta(minutes=2)))

    jr = svc.home_journey("default")
    assert len(jr["rooms"]) == 2
    assert len(jr["trails"]) >= 1
    assert jr["trails"][0]["from_room"] == "Study" and jr["trails"][0]["to_room"] == "Living Room"
    assert len(jr["anomalies"]) == 1 and "Study" in jr["anomalies"][0]["message"]


def test_pov_storyboard_storage_and_cleanup(svc):
    from conftest import b64, event, jpeg

    ev = event("keys", "put_down", minutes_ago=0, camera_id="wearable-cam", camera_name="Collar Cam", now=NOW)
    ev.extra = {
        "camera_mode": "wearable",
        "pov_storyboard_b64": [b64(jpeg(80, 60, (100, 40, 20))), b64(jpeg(80, 60, (40, 120, 60)))],
    }
    res = svc.ingest(ev)
    assert res["status"] == "created"
    last = svc.last_seen("default", "keys")
    assert last is not None and len(last["pov_urls"]) == 2
    assert list(svc.media.root.rglob("*_pov.jpg*")) != []
    assert svc.delete_sighting("default", last["id"]) is True
    assert list(svc.media.root.rglob("*_pov.jpg*")) == []
