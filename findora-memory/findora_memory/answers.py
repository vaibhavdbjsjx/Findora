"""Turn a parsed question + the stored memories into a friendly answer with photo evidence."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .models import Item, Sighting
from .nlq import ParsedQuery
from .timeutil import human_ago, human_when
from .vocabulary import EVENT_WORDS, display_for

PAST = {"put_down": "put down", "picked_up": "picked up", "carried_away": "carried away", "seen": "saw"}


def _suggestions(known: list[str]) -> list[str]:
    a = display_for(known[0]).lower() if known else "keys"
    b = display_for(known[1]).lower() if len(known) > 1 else "wallet"
    return [
        f"Where did I leave my {a}?",
        f"When did I last put down my {b}?",
        f"Did I take my {b} with me?",
        "What's on the table?",
        f"Show me everywhere my {a} have been today" if a.endswith("s") else f"Show me everywhere my {a} has been today",
        "What did I put down last?",
    ]


def _phrase(pq: ParsedQuery) -> str:
    return pq.time.phrase if pq.time else ""


def _out(intent: str, text: str, pq: ParsedQuery, evidence: Optional[list] = None, confidence: float = 0.0, known: Optional[list[str]] = None) -> dict:
    return {
        "intent": intent,
        "answer": text.strip(),
        "items": pq.labels,
        "evidence": evidence or [],
        "confidence": round(confidence, 2),
        "suggestions": _suggestions(known or []),
    }


def answer(svc, s: Session, user_id: str, pq: ParsedQuery, now: datetime) -> dict:
    items_db = s.scalars(select(Item).where(Item.user_id == user_id).order_by(Item.last_seen_at.desc())).all()
    known = [i.label for i in items_db]
    names = {i.label: i.display_name for i in items_db}

    def name_of(label: str) -> str:
        return names.get(label) or display_for(label)

    start = pq.time.start if pq.time else None
    end = pq.time.end if pq.time else None
    when = lambda sg: human_when(sg.last_seen, now, svc.tz)  # noqa: E731
    ago = lambda sg: human_ago(sg.last_seen, now)  # noqa: E731

    if pq.intent == "help":
        return _out("help", "Ask me about your things in plain English — where you left them, when you put them down, whether you took them with you, or what's on a table or in a room.", pq, known=known)

    if pq.intent == "essentials":
        if not known:
            return _out(pq.intent, "I haven't recorded any essentials yet. Show your keys, wallet, phone, bottle, or watch to the camera so I can track them before you head out.", pq, known=known)
        core = [lbl for lbl in known if (lbl in ("keys", "wallet", "phone", "watch", "bottle") or lbl not in ("glasses", "remote", "bag", "earbuds"))] or known
        pieces, evidence, confs = [], [], []
        for lbl in core[:5]:
            sg = svc.latest(s, user_id, lbl)
            if not sg:
                continue
            disp = name_of(lbl)
            if sg.event_type == "picked_up":
                pieces.append(f"{disp}: in hand ({ago(sg)})")
            elif sg.event_type == "carried_away":
                pieces.append(f"{disp}: carried away ({ago(sg)})")
            else:
                pieces.append(f"{disp}: {svc.where_text(sg)} ({ago(sg)})")
            d = svc.sighting_dict(sg, now)
            d["assessment"] = svc.assess(sg, now)
            evidence.append(d)
            confs.append(d["assessment"]["confidence"])
        text = "Quick essentials check: " + "; ".join(pieces) + "." if pieces else "No recent essentials spotted."
        return _out(pq.intent, text, pq, evidence, max(confs) if confs else 0.7, known=known)

    if pq.intent == "list_items":
        if not known:
            return _out(pq.intent, "I'm not tracking anything yet. Pick up your keys or wallet in front of a Findora camera and put them down — I'll remember where.", pq, known=known)
        parts = []
        for lbl in known:
            sg = svc.latest(s, user_id, lbl)
            parts.append(f"{name_of(lbl)} ({ago(sg)})" if sg else name_of(lbl))
        return _out(pq.intent, f"I'm keeping track of {len(known)} item{'s' if len(known) != 1 else ''}: " + ", ".join(parts) + ".", pq, confidence=1.0, known=known)

    if pq.intent == "stats":
        st = svc.stats(user_id)
        text = f"I've stored {st['memories']} memories ({st['memories_today']} today) about {st['items']} item{'s' if st['items'] != 1 else ''} across {st['cameras']} camera{'s' if st['cameras'] != 1 else ''}."
        if st["observations"] > st["memories"]:
            text += f" Merging repeated sightings saved {st['storage_saved_pct']}% of storage."
        return _out(pq.intent, text, pq, confidence=1.0, known=known)

    if pq.intent in ("where", "when", "history", "count", "did_take") and not pq.labels:
        all_names = ", ".join(name_of(k).lower() for k in known) or "keys, wallet, phone"
        return _out("clarify", f"Which item do you mean? I can look for your {all_names}.", pq, known=known)

    # ------------------------------------------------------------------ where
    if pq.intent == "where":
        parts, evidence, confs = [], [], []
        for lbl in pq.labels:
            disp, w = name_of(lbl).lower(), svc._it(lbl)
            sg = None
            color_miss = False
            if pq.color:
                sg = svc.latest_by_color(s, user_id, lbl, pq.color, start=start, end=end, camera=pq.place, anchor=pq.anchor)
                color_miss = sg is None
            if sg is None:
                sg = svc.latest(s, user_id, lbl, start=start, end=end, camera=pq.place, anchor=pq.anchor)
            if sg is None:
                any_sg = svc.latest(s, user_id, lbl)
                if any_sg is None:
                    parts.append(f"I haven't seen your {disp} yet — pick {w['obj']} up in front of a Findora camera and I'll remember where you put {w['obj']}.")
                else:
                    scope = " ".join(x for x in (_phrase(pq), f"in the {pq.place}" if pq.place else "", f"near the {pq.anchor}" if pq.anchor else "") if x)
                    parts.append(f"I didn't see your {disp} {scope}. The last time was {when(any_sg)} ({ago(any_sg)}), {svc.where_text(any_sg)}.")
                    d = svc.sighting_dict(any_sg, now)
                    d["assessment"] = svc.assess(any_sg, now)
                    evidence.append(d)
                    confs.append(d["assessment"]["confidence"])
                continue
            a = svc.assess(sg, now)
            where = svc.where_text(sg)
            shown_disp = f"{pq.color} {disp}" if (pq.color and not color_miss and not disp.startswith(pq.color)) else disp
            miss_note = f"I didn't specifically spot a {pq.color} {disp}, though the latest one: " if color_miss else ""
            if sg.event_type == "put_down":
                put_when = f"{human_when(sg.first_seen, now, svc.tz)} ({human_ago(sg.first_seen, now)})"
                still = f" and still saw {w['obj']} there {ago(sg)}" if (sg.last_seen - sg.first_seen).total_seconds() > 90 else ""
                text = f"{miss_note}You put your {shown_disp} down {where} {put_when}. I haven't seen {w['obj']} move since{still}, so {w['its']} most likely still there."
            elif sg.event_type == "seen":
                text = f"{miss_note}I last saw your {shown_disp} {where} {when(sg)} ({ago(sg)})."
            elif sg.event_type == "picked_up":
                text = f"{miss_note}You picked up your {shown_disp} {where} {when(sg)} ({ago(sg)}) and I didn't see you put {w['obj']} down after that — {w['its']} probably with you."
            else:
                text = f"{miss_note}Your {shown_disp} left the camera view in your hand {when(sg)} ({ago(sg)}), last seen {where}. Check your bag, pockets or the next room."
            parts.append(text)
            d = svc.sighting_dict(sg, now)
            d["assessment"] = a
            evidence.append(d)
            confs.append(a["confidence"])
        return _out("where", " ".join(parts), pq, evidence, max(confs) if confs else 0.0, known)

    # ------------------------------------------------------------------ when
    if pq.intent == "when":
        parts, evidence = [], []
        for lbl in pq.labels:
            disp, w = name_of(lbl).lower(), svc._it(lbl)
            sg = svc.latest(s, user_id, lbl, start=start, end=end, camera=pq.place, event_types=pq.event_types, anchor=pq.anchor)
            if sg is None:
                what = EVENT_WORDS.get((pq.event_types or ["seen"])[0], "seen")
                parts.append(f"I have no record of your {disp} being {what} {_phrase(pq)}.".replace("  ", " ").replace(" .", "."))
                continue
            subject = "I last saw your" if sg.event_type == "seen" else f"You {PAST[sg.event_type]} your"
            t = sg.last_seen if sg.event_type == "seen" else sg.first_seen
            parts.append(f"{subject} {disp} {human_when(t, now, svc.tz)} ({human_ago(t, now)}), {svc.where_text(sg)}.")
            evidence.append(svc.sighting_dict(sg, now))
        return _out("when", " ".join(parts), pq, evidence, 0.9 if evidence else 0.0, known)

    # ------------------------------------------------------------------ history
    if pq.intent == "history":
        rows: list[Sighting] = []
        for lbl in pq.labels:
            rows += s.scalars(svc._q(s).where(svc._filters(user_id, lbl, start, end, pq.place, pq.event_types, pq.anchor)).order_by(Sighting.last_seen.desc()).limit(25)).all()
        rows.sort(key=lambda r: r.last_seen, reverse=True)
        hist_names = " and ".join(name_of(lbl).lower() for lbl in pq.labels)
        if not rows:
            return _out("history", f"I don't have any memories of your {hist_names} {_phrase(pq)} yet.", pq, known=known)
        lines = [f"{EVENT_WORDS[r.event_type]} {svc.where_text(r)} {human_when(r.last_seen, now, svc.tz)}" for r in rows[:5]]
        more = f" …and {len(rows) - 5} more." if len(rows) > 5 else ""
        text = f"Here's your {hist_names} timeline{' ' + _phrase(pq) if pq.time else ''} ({len(rows)} memor{'ies' if len(rows) != 1 else 'y'}): " + "; ".join(lines) + "." + more
        return _out("history", text, pq, [svc.sighting_dict(r, now) for r in rows], 0.9, known)

    # ------------------------------------------------------------------ count
    if pq.intent == "count":
        parts = []
        for lbl in pq.labels:
            cond = svc._filters(user_id, lbl, start, end, pq.place, pq.event_types, pq.anchor)
            n = s.scalar(select(func.count(Sighting.id)).where(cond)) or 0
            verb = {"picked_up": "picked up", "put_down": "put down", "carried_away": "carried away"}.get((pq.event_types or [""])[0])
            disp = name_of(lbl).lower()
            scope = _phrase(pq) or "in total"
            parts.append(f"You {verb} your {disp} {n} time{'s' if n != 1 else ''} {scope}." if verb else f"I have {n} memor{'ies' if n != 1 else 'y'} of your {disp} {scope}.")
        return _out("count", " ".join(parts), pq, [], 1.0, known)

    # ------------------------------------------------------------------ did I take it?
    if pq.intent == "did_take":
        parts, evidence = [], []
        for lbl in pq.labels:
            disp, w = name_of(lbl).lower(), svc._it(lbl)
            sg = svc.latest(s, user_id, lbl, start=start, end=end)
            if sg is None:
                parts.append(f"I haven't seen your {disp} {_phrase(pq) or 'yet'}, so I can't tell.")
                continue
            if sg.event_type == "carried_away":
                parts.append(f"Yes — your {disp} left the {sg.camera.name} camera in your hand {when(sg)} ({ago(sg)}), so {w['its']} most likely with you.")
            elif sg.event_type == "picked_up":
                parts.append(f"Probably — you picked {w['obj']} up {when(sg)} ({ago(sg)}) and I didn't see you put {w['obj']} down again.")
            else:
                parts.append(f"Probably not — the last time I saw your {disp}, {w['it']} {w['was']} {svc.where_text(sg)} {when(sg)} ({ago(sg)}).")
            d = svc.sighting_dict(sg, now)
            d["assessment"] = svc.assess(sg, now)
            evidence.append(d)
        return _out("did_take", " ".join(parts), pq, evidence, 0.75 if evidence else 0.0, known)

    # ------------------------------------------------------------------ what's on the table / in the kitchen?
    if pq.intent == "what_place":
        rel = "in" if pq.anchor == "cabinet" else "on"
        place_txt = " ".join(x for x in (f"{rel} the {display_for(pq.anchor).lower()}" if pq.anchor else "", f"in the {pq.place}" if pq.place else "") if x) or "there"
        current, evidence = [], []
        for lbl in known:
            sg = svc.latest(s, user_id, lbl)
            if sg is None or sg.event_type not in ("put_down", "seen"):
                continue
            if pq.anchor and sg.anchor != pq.anchor:
                continue
            if pq.place and pq.place.lower() not in sg.camera.name.lower() and pq.place.lower() != sg.camera.camera_id.lower():
                continue
            if start and sg.last_seen < start.replace(tzinfo=None):
                continue
            current.append(f"your {name_of(lbl).lower()} ({ago(sg)})")
            evidence.append(svc.sighting_dict(sg, now))
        prefix = place_txt[0].upper() + place_txt[1:]
        if current:
            return _out("what_place", f"{prefix} I last saw " + ", ".join(current) + ".", pq, evidence, 0.85, known)
        past = s.scalars(svc._q(s).where(svc._filters(user_id, None, start, end, pq.place, None, pq.anchor)).order_by(Sighting.last_seen.desc()).limit(5)).all()
        if past:
            seen_names = ", ".join(sorted({p.item.display_name.lower() for p in past}))
            return _out("what_place", f"Nothing is {place_txt} right now as far as I know. Earlier I saw your {seen_names} there.", pq, [svc.sighting_dict(p, now) for p in past], 0.6, known)
        return _out("what_place", f"I haven't seen any of your things {place_txt} yet.", pq, [], 0.5, known)

    # ------------------------------------------------------------------ recent activity
    if pq.intent == "recent":
        rows = s.scalars(svc._q(s).where(svc._filters(user_id, None, start, end, pq.place, pq.event_types, pq.anchor)).order_by(Sighting.last_seen.desc()).limit(6)).all()
        if not rows:
            return _out("recent", f"No memories {_phrase(pq) or 'yet'}.".replace("  ", " "), pq, known=known)
        r = rows[0]
        disp = r.item.display_name.lower()
        if r.event_type == "seen":
            text = f"Most recently I saw your {disp} {svc.where_text(r)} ({human_ago(r.last_seen, now)})."
        else:
            text = f"The last thing you {PAST[r.event_type]} was your {disp} — {svc.where_text(r)}, {human_ago(r.last_seen, now)}."
        if len(rows) > 1:
            text += " Before that: " + "; ".join(f"{p.item.display_name.lower()} {EVENT_WORDS[p.event_type]} {human_ago(p.last_seen, now)}" for p in rows[1:4]) + "."
        return _out("recent", text, pq, [svc.sighting_dict(x, now) for x in rows], 0.9, known)

    return _out("unknown", "I'm not sure what you're asking. Try one of the questions below.", pq, known=known)
