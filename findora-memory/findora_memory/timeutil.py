"""Time helpers: UTC storage, local-time display, human phrases ("today at 7:42 PM", "25 minutes ago")."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from typing import Optional


def local_tz(name: Optional[str] = None) -> tzinfo:
    if name:
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo(name)
        except Exception:
            pass
    return datetime.now().astimezone().tzinfo or timezone.utc


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_db(dt: datetime) -> datetime:
    """Aware -> naive UTC (what we store). Naive input is assumed to already be UTC."""
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def from_db(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def iso(dt: Optional[datetime]) -> Optional[str]:
    d = from_db(dt)
    return d.isoformat().replace("+00:00", "Z") if d else None


def clock(dt_local: datetime) -> str:
    h = dt_local.hour % 12 or 12
    return f"{h}:{dt_local.minute:02d} {'AM' if dt_local.hour < 12 else 'PM'}"


def human_when(dt: datetime, now: datetime, tz: tzinfo) -> str:
    d = from_db(dt).astimezone(tz)
    n = from_db(now).astimezone(tz)
    days = (n.date() - d.date()).days
    if days == 0:
        return f"today at {clock(d)}"
    if days == 1:
        return f"yesterday at {clock(d)}"
    if 1 < days < 7:
        return f"on {d.strftime('%A')} at {clock(d)}"
    if d.year == n.year:
        return f"on {d.day} {d.strftime('%b')} at {clock(d)}"
    return f"on {d.day} {d.strftime('%b %Y')} at {clock(d)}"


def human_ago(dt: datetime, now: datetime) -> str:
    s = (from_db(now) - from_db(dt)).total_seconds()
    if s < 0:
        return "just now"
    if s < 45:
        return "just now"
    if s < 90:
        return "a minute ago"
    if s < 3600:
        return f"{int(round(s / 60))} minutes ago"
    if s < 5400:
        return "an hour ago"
    if s < 86400:
        return f"{int(round(s / 3600))} hours ago"
    if s < 172800:
        return "a day ago"
    return f"{int(s // 86400)} days ago"


def start_of_day(d: datetime) -> datetime:
    return d.replace(hour=0, minute=0, second=0, microsecond=0)


def day_offset(d: datetime, days: int) -> datetime:
    return start_of_day(d) + timedelta(days=days)
