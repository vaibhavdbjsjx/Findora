"""Natural-language question understanding (offline, deterministic, fully unit-tested).

    "Where did I leave my keys?"                 -> intent=where, labels=[keys]
    "when did i put my wallat down yesterday"   -> intent=when, labels=[wallet], time=yesterday, events=[put_down]
    "did I take my phone with me?"              -> intent=did_take, labels=[phone]
    "what's on the kitchen table?"              -> intent=what_place, anchor=table, place=Kitchen
    "how many times did I pick up my keys today"-> intent=count, events=[picked_up], time=today
    "show me everywhere my glasses have been"   -> intent=history
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Optional

from rapidfuzz import fuzz

from .timeutil import day_offset, start_of_day
from .vocabulary import ANCHORS, ITEMS

STOPWORDS = {
    "where", "when", "what", "which", "who", "how", "have", "has", "had", "did", "does", "the", "this", "that", "there",
    "last", "latest", "leave", "left", "keep", "kept", "put", "placed", "place", "seen", "see", "saw", "find", "found",
    "lost", "today", "yesterday", "morning", "evening", "afternoon", "night", "week", "time", "times", "many", "often",
    "show", "tell", "with", "from", "into", "onto", "about", "could", "would", "should", "please", "recently", "since",
    "after", "before", "hours", "minutes", "days", "ago", "were", "was", "are", "is", "my", "your", "our", "their",
    "everything", "everywhere", "anything", "items", "things", "history", "take", "took", "carry", "carried", "bring",
    "brought", "grab", "grabbed", "pick", "picked", "drop", "dropped", "down", "kitchen", "bedroom", "room", "office",
    "living", "hall", "table", "desk", "sofa", "couch", "chair", "shelf", "drawer", "count", "help", "been", "them",
    "thing", "stuff", "mine", "near", "inside", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}
ROOM_WORDS = ["living room", "bedroom", "kitchen", "hall", "hallway", "office", "study", "garage", "bathroom", "dining room", "balcony", "entrance", "lounge"]
COLOR_WORDS = {
    "black": "black", "dark": "black", "brown": "brown", "tan": "brown", "leather": "brown",
    "blue": "blue", "navy": "blue", "red": "red", "maroon": "red", "green": "green",
    "white": "white", "silver": "gray", "grey": "gray", "gray": "gray",
    "yellow": "yellow", "gold": "yellow", "golden": "yellow", "orange": "orange",
    "purple": "purple", "violet": "purple", "pink": "pink",
}
NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "few": 3, "couple of": 2, "couple": 2}
UNIT = {"minute": 60, "min": 60, "mins": 60, "hour": 3600, "hr": 3600, "hrs": 3600, "day": 86400, "week": 604800}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DAY_PARTS = {"morning": (5, 12), "afternoon": (12, 17), "evening": (17, 21), "night": (21, 29)}
PICK_RE = r"\b(pick(ed)?( it| them)? up|grab(bed)?|took|take|lift(ed)?)\b"
PUT_RE = r"\b(put|leave|left|drop(ped)?|keep|kept|place(d)?|set( it)? down|kept)\b"
CARRY_RE = r"\b(carr(y|ied)|took (it |them )?(out|away|with)|take (it |them )?(out|away|with))\b"


@dataclass
class TimeRange:
    start: Optional[datetime]  # aware UTC
    end: Optional[datetime]  # aware UTC
    phrase: str


@dataclass
class ParsedQuery:
    raw: str
    text: str
    intent: str
    labels: list[str] = field(default_factory=list)
    time: Optional[TimeRange] = None
    place: Optional[str] = None
    anchor: Optional[str] = None
    color: Optional[str] = None
    event_types: Optional[list[str]] = None

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "labels": self.labels,
            "place": self.place,
            "anchor": self.anchor,
            "color": self.color,
            "event_types": self.event_types,
            "time": None
            if self.time is None
            else {
                "phrase": self.time.phrase,
                "start": self.time.start.isoformat() if self.time.start else None,
                "end": self.time.end.isoformat() if self.time.end else None,
            },
        }


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"'s\b", "", t)
    t = re.sub(r"[^a-z0-9:\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _num(tok: Optional[str]) -> int:
    if not tok:
        return 1
    tok = tok.strip()
    return int(tok) if tok.isdigit() else NUM_WORDS.get(tok, 1)


def _clock_to_today(h: int, m: int, ampm: Optional[str], now: datetime) -> datetime:
    if ampm == "pm" and h < 12:
        h += 12
    if ampm == "am" and h == 12:
        h = 0
    cand = now.replace(hour=h % 24, minute=m, second=0, microsecond=0)
    if ampm is None and h <= 12:  # "since 5" -> latest past 5:00 or 17:00
        later = cand + timedelta(hours=12)
        if later <= now and h < 12:
            cand = later
    if cand > now:
        cand -= timedelta(days=1)
    return cand


TIME_RE = r"(noon|midnight|(\d{1,2})(?::(\d{2}))?\s*(am|pm)?)"


def _parse_clock(m: re.Match, now: datetime) -> datetime:
    whole = m.group(1)
    if whole == "noon":
        return _clock_to_today(12, 0, "pm", now)
    if whole == "midnight":
        return start_of_day(now)
    return _clock_to_today(int(m.group(2)), int(m.group(3) or 0), m.group(4), now)


def parse_time(text: str, now_local: datetime) -> Optional[TimeRange]:
    """Return a local time window converted to UTC, or None."""
    n = now_local

    def rng(a: Optional[datetime], b: Optional[datetime], phrase: str) -> TimeRange:
        return TimeRange(a.astimezone(timezone.utc) if a else None, b.astimezone(timezone.utc) if b else None, phrase)

    m = re.search(r"\b(\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|few|couple of|couple)\s+(minute|min|mins|hour|hr|hrs|day|week)s?\s+ago\b", text)
    if m:
        secs = _num(m.group(1)) * UNIT[m.group(2)]
        centre = n - timedelta(seconds=secs)
        half = timedelta(seconds=max(600, secs * 0.25))
        return rng(centre - half, min(n, centre + half), m.group(0))

    m = re.search(r"\b(?:in the |within the |during the )?(?:last|past)\s+(\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|few|couple of|couple)?\s*(minute|min|mins|hour|hr|hrs|day|week)s?\b", text)
    if m and not re.search(r"\blast (night|week)\b", text[m.start():m.end() + 1]):
        secs = _num(m.group(1)) * UNIT[m.group(2)]
        return rng(n - timedelta(seconds=secs), n, m.group(0).strip())

    if re.search(r"\bday before yesterday\b", text):
        return rng(day_offset(n, -2), day_offset(n, -1), "the day before yesterday")

    m = re.search(r"\byesterday (morning|afternoon|evening|night)\b", text)
    if m:
        a, b = DAY_PARTS[m.group(1)]
        base = day_offset(n, -1)
        return rng(base + timedelta(hours=a), base + timedelta(hours=b), m.group(0))

    if re.search(r"\blast night\b", text):
        base = day_offset(n, -1)
        return rng(base + timedelta(hours=18), min(n, base + timedelta(hours=29)), "last night")

    m = re.search(r"\b(?:this|in the) (morning|afternoon|evening)\b|\btonight\b", text)
    if m:
        part = m.group(1) or "evening"
        a, b = DAY_PARTS[part] if m.group(1) else (17, 29)
        base = start_of_day(n)
        return rng(base + timedelta(hours=a), min(n, base + timedelta(hours=b)), m.group(0))

    if re.search(r"\byesterday\b", text):
        return rng(day_offset(n, -1), day_offset(n, 0), "yesterday")

    m = re.search(r"\b(since|after|before)\s+" + TIME_RE + r"\b", text)
    if m:
        t = _parse_clock(re.match(TIME_RE, text[m.start(2):]), n)
        if m.group(1) in ("since", "after"):
            return rng(t, n, m.group(0))
        return rng(start_of_day(t), t, m.group(0))

    if re.search(r"\btoday\b", text):
        return rng(start_of_day(n), n, "today")

    if re.search(r"\bthis week\b", text):
        start = day_offset(n, -n.weekday())
        return rng(start, n, "this week")

    if re.search(r"\blast week\b", text):
        this_monday = day_offset(n, -n.weekday())
        return rng(this_monday - timedelta(days=7), this_monday, "last week")

    m = re.search(r"\b(?:on |last )?(" + "|".join(WEEKDAYS) + r")\b", text)
    if m:
        wd = WEEKDAYS.index(m.group(1))
        back = (n.weekday() - wd) % 7
        if "last " + m.group(1) in text and back == 0:
            back = 7
        start = day_offset(n, -back)
        return rng(start, min(n, start + timedelta(days=1)), m.group(0).strip())
    return None


class QueryParser:
    def __init__(self, tz: tzinfo, known_items: Optional[dict[str, list[str]]] = None, places: Optional[list[str]] = None, anchors: Optional[list[str]] = None):
        self.tz = tz
        self.alias_to_label: dict[str, str] = {}
        for label, meta in ITEMS.items():
            for a in [label, *meta["aliases"], meta["display"].lower()]:
                self.alias_to_label[normalize(a)] = label
        for label, aliases in (known_items or {}).items():
            for a in [label, label.replace("_", " "), *aliases]:
                if label in ITEMS:
                    self.alias_to_label.setdefault(normalize(a), label)
                else:  # personal items ("Car key") win over generic words ("car key" -> keys)
                    self.alias_to_label[normalize(a)] = label
        self.anchor_alias: dict[str, str] = {}
        for label, aliases in ANCHORS.items():
            for a in aliases:
                self.anchor_alias[normalize(a)] = label
        for a in anchors or []:  # named zones from the cameras ("key hook", "shoe rack")
            self.anchor_alias.setdefault(normalize(a), a)
        self.places = [p for p in (places or []) if p]

    # ------------------------------------------------------------------
    def _ngrams(self, tokens: list[str], table: dict[str, str]) -> tuple[list[str], set[int]]:
        found, used = [], set()
        for n in (3, 2, 1):
            for i in range(len(tokens) - n + 1):
                if any(j in used for j in range(i, i + n)):
                    continue
                phrase = " ".join(tokens[i : i + n])
                if phrase in table:
                    found.append((i, table[phrase]))
                    used.update(range(i, i + n))
        found.sort()
        out = []
        for _, lbl in found:
            if lbl not in out:
                out.append(lbl)
        return out, used

    def _scan(self, tokens: list[str]) -> tuple[list[str], list[str], set[int]]:
        """Longest phrase first across items AND places, so 'key hook' is a place, not 'key'."""
        items, anchors, used = [], [], set()
        for n in (3, 2, 1):
            for i in range(len(tokens) - n + 1):
                if any(j in used for j in range(i, i + n)):
                    continue
                phrase = " ".join(tokens[i : i + n])
                if phrase in self.alias_to_label:
                    items.append((i, self.alias_to_label[phrase]))
                elif phrase in self.anchor_alias:
                    anchors.append((i, self.anchor_alias[phrase]))
                else:
                    continue
                used.update(range(i, i + n))
        uniq = lambda pairs: list(dict.fromkeys(lbl for _, lbl in sorted(pairs)))  # noqa: E731
        return uniq(items), uniq(anchors), used

    def find_items(self, text: str) -> list[str]:
        tokens = text.split()
        labels, _, used = self._scan(tokens)
        singles = [a for a in self.alias_to_label if " " not in a and len(a) >= 4]
        for i, tok in enumerate(tokens):
            if i in used or len(tok) < 4 or tok in STOPWORDS or tok in COLOR_WORDS or tok.isdigit():
                continue
            best, best_score = None, 0.0
            for a in singles:
                score = max(fuzz.ratio(tok, a), fuzz.ratio(tok.rstrip("sz"), a.rstrip("s")))
                if score > best_score:
                    best, best_score = a, score
            if best is not None and best_score >= 80:
                lbl = self.alias_to_label[best]
                if lbl not in labels:
                    labels.append(lbl)
        return labels

    def find_anchor(self, text: str) -> Optional[str]:
        _, anchors, _ = self._scan(text.split())
        return anchors[0] if anchors else None

    def find_color(self, text: str) -> Optional[str]:
        for tok in text.split():
            if tok in COLOR_WORDS:
                return COLOR_WORDS[tok]
        return None

    def find_place(self, text: str) -> Optional[str]:
        for p in sorted(self.places, key=len, reverse=True):
            np_ = normalize(p)
            if np_ and re.search(r"\b" + re.escape(np_) + r"\b", text):
                return p
        for p in self.places:  # fuzzy, e.g. "bed room" vs "Bedroom"
            np_ = normalize(p)
            if len(np_) >= 5 and fuzz.partial_ratio(np_.replace(" ", ""), text.replace(" ", "")) >= 92:
                return p
        for w in ROOM_WORDS:
            if re.search(r"\b" + w + r"\b", text):
                return w.title()
        return None

    # ------------------------------------------------------------------
    def parse(self, question: str, now: Optional[datetime] = None) -> ParsedQuery:
        now = now or datetime.now(timezone.utc)
        now_local = now.astimezone(self.tz)
        text = normalize(question)
        labels = self.find_items(text)
        tr = parse_time(text, now_local)
        place = self.find_place(text)
        anchor = self.find_anchor(text)
        color = self.find_color(text)
        if anchor and labels and anchor in labels:
            anchor = None

        events = None
        if re.search(CARRY_RE, text):
            events = ["carried_away"]
        elif re.search(PICK_RE, text) and not re.search(r"\bpick(ed)? (it |them )?up from\b", text):
            events = ["picked_up"]
        elif re.search(PUT_RE, text):
            events = ["put_down"]

        intent = "unknown"
        if re.search(r"\b(help|what can you do|how does (this|it) work|what can i ask)\b", text):
            intent = "help"
        elif re.search(r"\b(ready to leave|check (my )?essentials|leaving home|am i missing|forgetting anything|leave anything behind|going out)\b", text):
            intent = "essentials"
        elif re.search(r"\bhow (many|often)\b|\bnumber of times\b|\bcount\b", text):
            intent = "count"
        elif re.search(r"\b(did|do|have) (i|we) (take|took|carry|carried|bring|brought|grab|grabbed|have|pack|packed)\b|\bwith me\b|\bdo i have\b", text) and labels:
            intent = "did_take"
        elif re.search(r"\b(history|timeline|log|every ?time|everywhere|all (the )?(places|times)|track record|movements?|journey)\b|\bwhere (has|have) .* been\b|\bshow me all\b", text):
            intent = "history"
        elif re.search(r"^(when|what time|at what time)\b|\bwhen (did|was|were)\b|\bwhat time\b", text):
            intent = "when"
        elif re.search(r"\b(what|which) (items|things|objects)\b|\blist (items|things|everything)\b|\bwhat do you (track|remember|know)\b|\bwhat are you tracking\b", text):
            intent = "list_items"
        elif re.search(r"\b(stats|statistics|summary|overview|report)\b", text):
            intent = "stats"
        elif not labels and re.search(r"\b(last|latest|most recent|recent(ly)?)\b", text) and re.search(r"\b(thing|item|activity|event|memor(y|ies)|put|left|leave|pick|picked|did i|happened)\b", text):
            intent = "recent"
        elif not labels and (place or anchor) and re.search(r"\b(what|anything|which|show|list|is there)\b", text):
            intent = "what_place"
        elif labels:
            intent = "where"
        elif place or anchor:
            intent = "what_place"
        elif tr is not None or re.search(r"\bwhat happened\b", text):
            intent = "recent"
        if intent == "where" and events == ["picked_up"] and not re.search(r"\bwhere\b", text):
            intent = "when"
        return ParsedQuery(question, text, intent, labels, tr, place, anchor, color, events)
