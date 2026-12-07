"""Natural-language question understanding."""

from datetime import datetime, timedelta, timezone

import pytest

from conftest import NOW
from findora_memory.nlq import QueryParser, normalize, parse_time

UTC = timezone.utc
P = QueryParser(UTC, places=["Living Room", "Bedroom", "Kitchen"])


@pytest.mark.parametrize(
    "q,intent,labels",
    [
        ("Where did I leave my keys?", "where", ["keys"]),
        ("where are my car keys", "where", ["keys"]),
        ("I can't find my wallet!!", "where", ["wallet"]),
        ("wheres my wallat", "where", ["wallet"]),
        ("where is my fone", "where", ["phone"]),
        ("Where did I put my specs and my purse?", "where", ["glasses", "wallet"]),
        ("Have you seen my AirPods?", "where", ["earbuds"]),
        ("When did I last put my wallet down?", "when", ["wallet"]),
        ("what time did I pick up my phone", "when", ["phone"]),
        ("Did I take my wallet with me?", "did_take", ["wallet"]),
        ("do i have my keys", "did_take", ["keys"]),
        ("how many times did I pick up my keys today", "count", ["keys"]),
        ("show me the history of my phone", "history", ["phone"]),
        ("where has my wallet been this week", "history", ["wallet"]),
        ("What's on the table?", "what_place", []),
        ("what did you see in the kitchen", "what_place", []),
        ("what did I put down last", "recent", []),
        ("what items do you track", "list_items", []),
        ("help", "help", []),
        ("give me a summary", "stats", []),
        ("where did i leave it", "unknown", []),
    ],
)
def test_intents_and_items(q, intent, labels):
    pq = P.parse(q, NOW)
    assert pq.intent == intent, pq
    assert pq.labels == labels


def test_event_filters():
    assert P.parse("when did I put my keys down", NOW).event_types == ["put_down"]
    assert P.parse("when did I pick up my keys", NOW).event_types == ["picked_up"]
    assert P.parse("when did I carry my wallet out", NOW).event_types == ["carried_away"]
    assert P.parse("where are my keys", NOW).event_types is None


def test_places_and_anchors():
    pq = P.parse("what's on the kitchen counter", NOW)
    assert pq.anchor == "counter" and pq.place == "Kitchen"
    pq = P.parse("where are my keys in the bedroom", NOW)
    assert pq.place == "Bedroom" and pq.labels == ["keys"]
    assert P.parse("anything on the bedside table?", NOW).anchor == "nightstand"


def test_known_items_from_database():
    p = QueryParser(UTC, known_items={"id_card": ["id card"]})
    assert p.parse("where is my id card", NOW).labels == ["id_card"]


def test_stopwords_never_match_items():
    pq = P.parse("where did I leave the thing I had this morning", NOW)
    assert pq.labels == []


def _tr(text):
    return parse_time(normalize(text), NOW)


def test_time_today_yesterday():
    t = _tr("today")
    assert t.start == datetime(2026, 11, 20, tzinfo=UTC) and t.end == NOW
    t = _tr("yesterday")
    assert t.start == datetime(2026, 11, 19, tzinfo=UTC) and t.end == datetime(2026, 11, 20, tzinfo=UTC)
    t = _tr("the day before yesterday")
    assert t.start == datetime(2026, 11, 18, tzinfo=UTC)


def test_time_day_parts():
    t = _tr("this morning")
    assert t.start == datetime(2026, 11, 20, 5, tzinfo=UTC) and t.end == datetime(2026, 11, 20, 12, tzinfo=UTC)
    t = _tr("yesterday evening")
    assert t.start == datetime(2026, 11, 19, 17, tzinfo=UTC) and t.end == datetime(2026, 11, 19, 21, tzinfo=UTC)
    t = _tr("last night")
    assert t.start == datetime(2026, 11, 19, 18, tzinfo=UTC) and t.end == datetime(2026, 11, 20, 5, tzinfo=UTC)


def test_time_relative():
    t = _tr("in the last 2 hours")
    assert t.start == NOW - timedelta(hours=2) and t.end == NOW
    t = _tr("past hour")
    assert t.start == NOW - timedelta(hours=1)
    t = _tr("30 minutes ago")
    assert t.start < NOW - timedelta(minutes=30) < t.end
    t = _tr("a few days ago")
    assert t.start < NOW - timedelta(days=3) < t.end


def test_time_clock_and_weekday():
    t = _tr("since 5pm")
    assert t.start == datetime(2026, 11, 20, 17, tzinfo=UTC) and t.end == NOW
    t = _tr("before 10:30 am")
    assert t.start == datetime(2026, 11, 20, tzinfo=UTC) and t.end == datetime(2026, 11, 20, 10, 30, tzinfo=UTC)
    t = _tr("since 9")  # no am/pm: the most recent 9 o'clock (9 AM, because 9 PM is still ahead)
    assert t.start == datetime(2026, 11, 20, 9, tzinfo=UTC)
    t = _tr("on monday")
    assert t.start == datetime(2026, 11, 16, tzinfo=UTC) and t.end == datetime(2026, 11, 17, tzinfo=UTC)
    t = _tr("this week")
    assert t.start == datetime(2026, 11, 16, tzinfo=UTC)
    t = _tr("last week")
    assert t.start == datetime(2026, 11, 9, tzinfo=UTC) and t.end == datetime(2026, 11, 16, tzinfo=UTC)
    assert _tr("where are my keys") is None
