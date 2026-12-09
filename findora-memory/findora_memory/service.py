"""Findora Memory service — stores object memories and answers questions about them.

Storage rules (keeps the database small and meaningful — project objective 4):
  * every event_id is stored once (retries from the vision engine are harmless),
  * repeated "seen" events of an item at the same place are merged into ONE sighting
    (first_seen .. last_seen, observations++), keeping the sharpest photo,
  * picked_up / put_down / carried_away are always their own memories,
  * images are re-encoded (EXIF/GPS stripped), thumbnailed and optionally encrypted.
"""

from __future__ import annotations

import base64
import binascii
import csv
import io
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.orm import Session, joinedload

from .config import Settings
from .contracts import DetectionEvent
from .db import Database
from .media import MediaError, MediaStore
from .models import Camera, IngestedEvent, Item, Sighting
from .nlq import ParsedQuery, QueryParser
from .timeutil import from_db, human_ago, human_when, iso, local_tz, to_db, utcnow
from .vocabulary import EVENT_WORDS, ITEMS, display_for, icon_for, plural

log = logging.getLogger("findora.memory")


def _b64(data: Optional[str]) -> Optional[bytes]:
    if not data:
        return None
    if "," in data[:64]:  # tolerate data URLs
        data = data.split(",", 1)[1]
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MediaError(f"invalid base64 image: {exc}") from exc


class MemoryService:
    def __init__(self, settings: Optional[Settings] = None, db: Optional[Database] = None, media: Optional[MediaStore] = None):
        self.settings = settings or Settings.from_env()
        self.db = db or Database(self.settings.db_url)
        self.media = media or MediaStore(self.settings.media_dir, self.settings.encrypt_media, self.settings.media_key)
        self.tz = local_tz(self.settings.timezone)
        self._write_lock = threading.Lock()
        self.started_at = time.time()

    # ================================================================== helpers
    def _url(self, rel: Optional[str]) -> Optional[str]:
        return f"{self.settings.url_prefix}/media/{rel}" if rel else None

    @staticmethod
    def _it(label: str) -> dict:
        p = plural(label)
        return {"it": "they" if p else "it", "It": "They" if p else "It", "obj": "them" if p else "it", "was": "were" if p else "was", "is": "are" if p else "is", "its": "they're" if p else "it's", "Its": "They're" if p else "It's"}

    def _get_item(self, s: Session, user_id: str, label: str, display: Optional[str], category: Optional[str] = None) -> Item:
        category = category or (label if label in ITEMS else None)
        item = s.scalars(select(Item).where(Item.user_id == user_id, Item.label == label)).first()
        if item is None:
            name = display if (display and label not in ITEMS) else display_for(label, display)
            item = Item(user_id=user_id, label=label, display_name=name, category=category, icon=icon_for(category or label), created_at=to_db(utcnow()), sightings_count=0)
            s.add(item)
            s.flush()
        else:
            if category and not item.category:
                item.category = category
            if display and label not in ITEMS and item.display_name != display:
                item.display_name = display  # personal item renamed
        return item

    def _get_camera(self, s: Session, user_id: str, camera_id: str, name: str, ts: datetime) -> Camera:
        cam = s.scalars(select(Camera).where(Camera.user_id == user_id, Camera.camera_id == camera_id)).first()
        if cam is None:
            cam = Camera(user_id=user_id, camera_id=camera_id, name=name, created_at=to_db(utcnow()), last_event_at=ts)
            s.add(cam)
            s.flush()
        else:
            if name and cam.name != name:
                cam.name = name
            cam.last_event_at = max(cam.last_event_at or ts, ts)
        return cam

    def _save_pov_storyboard(self, sg: Sighting, raw_frames: Optional[list], when: datetime) -> None:
        if not raw_frames or not isinstance(raw_frames, list):
            return
        old_paths = list((sg.extra or {}).get("pov_paths") or [])
        saved: list[str] = []
        for b64_img in raw_frames[:3]:
            raw = _b64(b64_img) if isinstance(b64_img, str) else None
            if not raw:
                continue
            try:
                saved.append(self.media.save_image(raw, "pov", when, 480))
            except MediaError:
                continue
        if saved:
            extra = dict(sg.extra or {})
            extra["pov_paths"] = saved
            sg.extra = extra
            for p in old_paths:
                self.media.delete(p)

    def _save_images(self, sg: Sighting, snapshot: Optional[bytes], crop: Optional[bytes], when: datetime) -> None:
        old = (sg.snapshot_path, sg.crop_path, sg.thumb_path)
        if snapshot:
            sg.snapshot_path = self.media.save_image(snapshot, "snapshot", when, 1280)
        if crop:
            sg.crop_path = self.media.save_image(crop, "crop", when, 640)
        src = crop or snapshot
        if src:
            sg.thumb_path = self.media.save_thumbnail(src, when)
        for o, n in zip(old, (sg.snapshot_path, sg.crop_path, sg.thumb_path)):
            if o and o != n:
                self.media.delete(o)

    # ================================================================== ingest
    def ingest(self, ev: DetectionEvent, snapshot: Optional[bytes] = None, crop: Optional[bytes] = None) -> dict:
        snapshot = snapshot if snapshot is not None else _b64(ev.snapshot_jpeg_b64)
        crop = crop if crop is not None else _b64(ev.crop_jpeg_b64)
        raw_extra = dict(ev.extra or {})
        pov_frames = raw_extra.pop("pov_storyboard_b64", None)
        ts = to_db(ev.timestamp)
        loc = ev.location
        loc_key = loc.anchor or loc.region or ""
        with self._write_lock, self.db.session() as s:
            dup = s.get(IngestedEvent, ev.event_id)
            if dup is not None:
                return {"status": "duplicate", "sighting_id": dup.sighting_id, "label": ev.label}
            item = self._get_item(s, ev.user_id, ev.label, ev.display_name, getattr(ev, "category", None))
            cam = self._get_camera(s, ev.user_id, ev.camera_id, ev.camera_name, ts)
            latest = s.scalars(select(Sighting).where(Sighting.item_id == item.id).order_by(Sighting.last_seen.desc(), Sighting.id.desc()).limit(1)).first()

            merge = False
            if latest is not None and latest.camera_pk == cam.id and (latest.anchor or latest.region or "") == loc_key:
                gap = (ts - latest.last_seen).total_seconds()
                if ev.event_type == "seen" and latest.event_type in ("seen", "put_down") and -5 <= gap <= self.settings.merge_window_s:
                    merge = True
                elif ev.event_type == latest.event_type and -5 <= gap <= 10:
                    merge = True  # duplicate burst of the same moment

            if merge:
                sg = latest
                sg.last_seen = max(sg.last_seen, ts)
                sg.observations += 1
                if ev.confidence > sg.confidence + 0.05 and (snapshot or crop):
                    self._save_images(sg, snapshot, crop, ts)
                    self._save_pov_storyboard(sg, pov_frames, ts)
                    sg.bbox = list(ev.bbox)
                    sg.frame_width, sg.frame_height = ev.frame_width, ev.frame_height
                sg.confidence = max(sg.confidence, ev.confidence)
                if ev.gps is not None:  # keep the most recent position
                    sg.gps_lat, sg.gps_lon, sg.gps_accuracy_m = ev.gps.lat, ev.gps.lon, ev.gps.accuracy_m
                status = "merged"
            else:
                sg = Sighting(
                    user_id=ev.user_id,
                    item_id=item.id,
                    camera_pk=cam.id,
                    event_type=ev.event_type,
                    first_seen=ts,
                    last_seen=ts,
                    observations=1,
                    confidence=ev.confidence,
                    bbox=list(ev.bbox),
                    frame_width=ev.frame_width,
                    frame_height=ev.frame_height,
                    near_hand=ev.near_hand,
                    track_id=ev.track_id,
                    anchor=loc.anchor,
                    relation=loc.relation,
                    region=loc.region,
                    location_text=(loc.description or "")[:160],
                    gps_lat=ev.gps.lat if ev.gps else None,
                    gps_lon=ev.gps.lon if ev.gps else None,
                    gps_accuracy_m=ev.gps.accuracy_m if ev.gps else None,
                    source=ev.source[:64],
                    extra=raw_extra,
                )
                self._save_images(sg, snapshot, crop, ts)
                self._save_pov_storyboard(sg, pov_frames, ts)
                s.add(sg)
                item.sightings_count = (item.sightings_count or 0) + 1
                status = "created"
            item.last_seen_at = max(item.last_seen_at or ts, ts)
            s.flush()
            s.add(IngestedEvent(event_id=ev.event_id, sighting_id=sg.id, received_at=to_db(utcnow())))
            log.info("%s %s %s %s (%s)", status.upper(), ev.event_type, ev.label, loc.description, ev.camera_name)
            return {"status": status, "sighting_id": sg.id, "label": ev.label}

    # ================================================================== views
    def where_text(self, sg: Sighting) -> str:
        cam = sg.camera.name if sg.camera else "camera"
        room = f"the {cam}" if not cam.lower().endswith(("camera", "cam", "webcam")) else f"view of the {cam}"
        hint = (sg.extra or {}).get("surface_hint")
        if sg.anchor and sg.location_text:
            loc = f"{sg.location_text} ({hint})" if hint else sg.location_text
            return f"{loc} in {room}"
        if sg.location_text:
            return f"in {room} ({sg.location_text})"
        return f"in {room}"

    def assess(self, sg: Sighting, now: Optional[datetime] = None) -> dict:
        now = now or utcnow()
        age_h = (from_db(now) - from_db(sg.last_seen)).total_seconds() / 3600
        w = self._it(sg.item.label)
        if sg.event_type in ("put_down", "seen"):
            conf = 0.95 if age_h < 1 else 0.85 if age_h < 6 else 0.7 if age_h < 24 else 0.55 if age_h < 72 else 0.4
            why = f"you put {w['obj']} down there and I haven't seen {w['obj']} move since" if sg.event_type == "put_down" else f"that's where I saw {w['obj']} last"
            return {"status": "likely_there", "confidence": conf, "text": f"Most likely still {self.where_text(sg)} — {why}."}
        if sg.event_type == "picked_up":
            return {"status": "in_hand", "confidence": 0.5, "text": f"You were holding {w['obj']} — {w['its']} probably with you, or set down somewhere the camera can't see."}
        return {"status": "carried_away", "confidence": 0.6, "text": f"{w['It']} left the camera view in your hand — check your bag, pockets or the next room."}

    def sighting_dict(self, sg: Sighting, now: Optional[datetime] = None) -> dict:
        now = now or utcnow()
        item = sg.item
        return {
            "id": sg.id,
            "label": item.label,
            "category": item.category or item.label,
            "display_name": item.display_name,
            "icon": item.icon,
            "event_type": sg.event_type,
            "event_text": EVENT_WORDS.get(sg.event_type, sg.event_type),
            "first_seen": iso(sg.first_seen),
            "last_seen": iso(sg.last_seen),
            "observations": sg.observations,
            "confidence": round(sg.confidence, 3),
            "camera_id": sg.camera.camera_id,
            "camera_name": sg.camera.name,
            "location": {"anchor": sg.anchor, "relation": sg.relation, "region": sg.region, "description": sg.location_text},
            "gps": (
                {"lat": sg.gps_lat, "lon": sg.gps_lon, "accuracy_m": sg.gps_accuracy_m,
                 "map_url": f"https://www.google.com/maps/search/?api=1&query={sg.gps_lat:.6f},{sg.gps_lon:.6f}"}
                if sg.gps_lat is not None and sg.gps_lon is not None else None
            ),
            "where_text": self.where_text(sg),
            "color": (sg.extra or {}).get("color"),
            "camera_mode": (sg.extra or {}).get("camera_mode") or "room",
            "near_hand": sg.near_hand,
            "bbox": sg.bbox,
            "frame_width": sg.frame_width,
            "frame_height": sg.frame_height,
            "snapshot_url": self._url(sg.snapshot_path),
            "crop_url": self._url(sg.crop_path),
            "thumb_url": self._url(sg.thumb_path),
            "pov_urls": [u for p in ((sg.extra or {}).get("pov_paths") or []) if (u := self._url(p))],
            "when_text": human_when(sg.last_seen, now, self.tz),
            "ago_text": human_ago(sg.last_seen, now),
        }

    def _q(self, s: Session):
        return select(Sighting).options(joinedload(Sighting.item), joinedload(Sighting.camera))

    def _filters(self, user_id: str, label: Optional[str] = None, start: Optional[datetime] = None, end: Optional[datetime] = None, camera: Optional[str] = None, event_types: Optional[list[str]] = None, anchor: Optional[str] = None):
        conds = [Sighting.user_id == user_id]
        if label:
            conds.append(Sighting.item.has(Item.label == label))
        if start:
            conds.append(Sighting.last_seen >= to_db(start))
        if end:
            conds.append(Sighting.first_seen <= to_db(end))
        if camera:
            c = camera.lower()
            conds.append(Sighting.camera.has(or_(func.lower(Camera.camera_id) == c, func.lower(Camera.name).contains(c))))
        if event_types:
            conds.append(Sighting.event_type.in_(event_types))
        if anchor:
            conds.append(Sighting.anchor == anchor)
        return and_(*conds)

    def latest(self, s: Session, user_id: str, label: str, **kw) -> Optional[Sighting]:
        return s.scalars(self._q(s).where(self._filters(user_id, label, **kw)).order_by(Sighting.last_seen.desc(), Sighting.id.desc()).limit(1)).first()

    def latest_by_color(self, s: Session, user_id: str, label: str, color: str, **kw) -> Optional[Sighting]:
        rows = s.scalars(self._q(s).where(self._filters(user_id, label, **kw)).order_by(Sighting.last_seen.desc(), Sighting.id.desc()).limit(25)).all()
        target = color.strip().lower()
        return next((r for r in rows if str((r.extra or {}).get("color") or "").lower() == target), None)

    # ================================================================== queries
    def list_items(self, user_id: str = "default") -> list[dict]:
        now = utcnow()
        with self.db.session() as s:
            items = s.scalars(select(Item).where(Item.user_id == user_id).order_by(Item.last_seen_at.desc())).all()
            out = []
            for it in items:
                last = self.latest(s, user_id, it.label)
                out.append(
                    {
                        "label": it.label,
                        "category": it.category or it.label,
                        "display_name": it.display_name,
                        "icon": it.icon,
                        "sightings": it.sightings_count,
                        "last_seen": iso(it.last_seen_at),
                        "last_sighting": self.sighting_dict(last, now) if last else None,
                        "assessment": self.assess(last, now) if last else None,
                    }
                )
            return out

    def item_detail(self, user_id: str, label: str, history_limit: int = 20) -> Optional[dict]:
        now = utcnow()
        with self.db.session() as s:
            it = s.scalars(select(Item).where(Item.user_id == user_id, Item.label == label)).first()
            if it is None:
                return None
            rows = s.scalars(self._q(s).where(self._filters(user_id, label)).order_by(Sighting.last_seen.desc()).limit(history_limit)).all()
            last = rows[0] if rows else None
            return {
                "label": it.label,
                "category": it.category or it.label,
                "display_name": it.display_name,
                "icon": it.icon,
                "sightings": it.sightings_count,
                "first_tracked": iso(it.created_at),
                "last_seen": iso(it.last_seen_at),
                "assessment": self.assess(last, now) if last else None,
                "history": [self.sighting_dict(r, now) for r in rows],
            }

    def last_seen(self, user_id: str, label: str) -> Optional[dict]:
        now = utcnow()
        with self.db.session() as s:
            sg = self.latest(s, user_id, label)
            if sg is None:
                return None
            d = self.sighting_dict(sg, now)
            d["assessment"] = self.assess(sg, now)
            return d

    def history(self, user_id: str = "default", label: Optional[str] = None, start: Optional[datetime] = None, end: Optional[datetime] = None, camera: Optional[str] = None, event_types: Optional[list[str]] = None, limit: int = 50, offset: int = 0) -> tuple[list[dict], int]:
        now = utcnow()
        with self.db.session() as s:
            cond = self._filters(user_id, label, start, end, camera, event_types)
            total = s.scalar(select(func.count(Sighting.id)).where(cond)) or 0
            rows = s.scalars(self._q(s).where(cond).order_by(Sighting.last_seen.desc(), Sighting.id.desc()).offset(offset).limit(limit)).all()
            return [self.sighting_dict(r, now) for r in rows], int(total)

    def get_sighting(self, user_id: str, sighting_id: int) -> Optional[dict]:
        with self.db.session() as s:
            sg = s.scalars(self._q(s).where(Sighting.id == sighting_id, Sighting.user_id == user_id)).first()
            return self.sighting_dict(sg) if sg else None

    def cameras(self, user_id: str = "default") -> list[dict]:
        with self.db.session() as s:
            rows = s.execute(
                select(Camera, func.count(Sighting.id)).outerjoin(Sighting, Sighting.camera_pk == Camera.id).where(Camera.user_id == user_id).group_by(Camera.id).order_by(Camera.name)
            ).all()
            return [{"camera_id": c.camera_id, "name": c.name, "sightings": n, "last_event": iso(c.last_event_at)} for c, n in rows]

    def home_journey(self, user_id: str = "default") -> dict:
        """Whole-home room board, cross-room movement trails, and routine anomalies."""
        now = utcnow()
        with self.db.session() as s:
            items = s.scalars(select(Item).where(Item.user_id == user_id).order_by(Item.last_seen_at.desc())).all()
            recent_rows = s.scalars(
                self._q(s).where(Sighting.user_id == user_id).order_by(Sighting.last_seen.desc(), Sighting.id.desc()).limit(200)
            ).all()

            rooms: dict[str, dict] = {}
            for cam in s.scalars(select(Camera).where(Camera.user_id == user_id).order_by(Camera.name)).all():
                key = cam.name.strip().lower()
                rooms.setdefault(
                    key,
                    {
                        "room": cam.name,
                        "resting": [],
                        "in_transit": [],
                        "total_sightings": 0,
                        "last_activity": human_ago(cam.last_event_at, now) if cam.last_event_at else None,
                    },
                )

            by_item: dict[str, list[Sighting]] = {}
            wearable_count = 0
            room_count = 0
            for sg in recent_rows:
                rkey = (sg.camera.name if sg.camera else "Camera").strip().lower()
                if rkey not in rooms:
                    rooms[rkey] = {
                        "room": sg.camera.name if sg.camera else "Camera",
                        "resting": [],
                        "in_transit": [],
                        "total_sightings": 0,
                        "last_activity": human_ago(sg.last_seen, now),
                    }
                rooms[rkey]["total_sightings"] += 1
                by_item.setdefault(sg.item.label, []).append(sg)
                if (sg.extra or {}).get("camera_mode") == "wearable":
                    wearable_count += 1
                else:
                    room_count += 1

            anomalies: list[dict] = []
            trails: list[dict] = []

            for it in items:
                sgs = by_item.get(it.label) or []
                if not sgs:
                    continue
                latest = sgs[0]
                latest_d = self.sighting_dict(latest, now)
                rkey = (latest.camera.name if latest.camera else "Camera").strip().lower()
                entry = {
                    "label": it.label,
                    "display_name": it.display_name,
                    "icon": it.icon,
                    "where_text": latest_d["where_text"],
                    "ago_text": latest_d["ago_text"],
                    "color": latest_d.get("color"),
                    "event_type": latest.event_type,
                    "thumb_url": latest_d.get("thumb_url") or latest_d.get("crop_url"),
                    "camera_mode": latest_d.get("camera_mode"),
                }
                if latest.event_type in ("picked_up", "carried_away"):
                    rooms[rkey]["in_transit"].append(entry)
                else:
                    rooms[rkey]["resting"].append(entry)

                # Routine anomaly check: compare latest placement vs most common placement spot when >= 3 sightings exist
                placements = [sg for sg in sgs if sg.event_type in ("put_down", "seen")]
                if len(placements) >= 3 and latest.event_type in ("put_down", "seen"):
                    spot_counts: dict[tuple[str, str], int] = {}
                    for sg in placements[1:]:
                        cam_n = sg.camera.name if sg.camera else "Camera"
                        spot_n = sg.anchor or "area"
                        spot_counts[(cam_n, spot_n)] = spot_counts.get((cam_n, spot_n), 0) + 1
                    if spot_counts:
                        (usual_cam, usual_spot), top_hits = max(spot_counts.items(), key=lambda kv: kv[1])
                        cur_cam = latest.camera.name if latest.camera else "Camera"
                        cur_spot = latest.anchor or "area"
                        if top_hits >= 2 and (cur_cam.lower() != usual_cam.lower() or cur_spot != usual_spot):
                            anomalies.append(
                                {
                                    "label": it.label,
                                    "display_name": it.display_name,
                                    "icon": it.icon,
                                    "usual": f"{usual_spot} in {usual_cam}",
                                    "current": latest_d["where_text"],
                                    "message": f"Usually in {usual_cam} ({usual_spot}), currently {latest_d['where_text']}.",
                                    "ago_text": latest_d["ago_text"],
                                }
                            )

                # Cross-room or spot movement transitions (chronological pairs)
                chron = list(reversed(sgs))
                for prev_sg, cur_sg in zip(chron, chron[1:]):
                    prev_cam = prev_sg.camera.name if prev_sg.camera else "Camera"
                    cur_cam = cur_sg.camera.name if cur_sg.camera else "Camera"
                    if prev_cam.lower() != cur_cam.lower() or (
                        prev_sg.location_text and cur_sg.location_text and prev_sg.location_text != cur_sg.location_text and cur_sg.event_type == "put_down"
                    ):
                        gap_s = max(0, int((from_db(cur_sg.last_seen) - from_db(prev_sg.last_seen)).total_seconds()))
                        gap_txt = f"{gap_s // 60}m" if gap_s >= 60 else f"{gap_s}s"
                        trails.append(
                            {
                                "id": f"{prev_sg.id}-{cur_sg.id}",
                                "label": it.label,
                                "display_name": it.display_name,
                                "icon": it.icon,
                                "from_room": prev_cam,
                                "to_room": cur_cam,
                                "from_where": self.where_text(prev_sg),
                                "to_where": self.where_text(cur_sg),
                                "duration_text": gap_txt,
                                "ago_text": human_ago(cur_sg.last_seen, now),
                                "ts": iso(cur_sg.last_seen),
                                "camera_mode": (cur_sg.extra or {}).get("camera_mode") or "room",
                            }
                        )

            trails.sort(key=lambda t: t["ts"], reverse=True)
            room_list = sorted(rooms.values(), key=lambda r: (len(r["resting"]) + len(r["in_transit"]), r["total_sightings"]), reverse=True)
            return {
                "rooms": room_list,
                "trails": trails[:12],
                "anomalies": anomalies,
                "counts": {"room": room_count, "wearable": wearable_count},
            }

    def stats(self, user_id: str = "default") -> dict:
        now = utcnow()
        local_midnight = from_db(now).astimezone(self.tz).replace(hour=0, minute=0, second=0, microsecond=0)
        with self.db.session() as s:
            total = s.scalar(select(func.count(Sighting.id)).where(Sighting.user_id == user_id)) or 0
            today = s.scalar(select(func.count(Sighting.id)).where(Sighting.user_id == user_id, Sighting.last_seen >= to_db(local_midnight))) or 0
            obs = s.scalar(select(func.coalesce(func.sum(Sighting.observations), 0)).where(Sighting.user_id == user_id)) or 0
            items = s.scalar(select(func.count(Item.id)).where(Item.user_id == user_id)) or 0
            cams = s.scalar(select(func.count(Camera.id)).where(Camera.user_id == user_id)) or 0
            by_type = dict(s.execute(select(Sighting.event_type, func.count(Sighting.id)).where(Sighting.user_id == user_id).group_by(Sighting.event_type)).all())
        return {
            "items": int(items),
            "cameras": int(cams),
            "memories": int(total),
            "memories_today": int(today),
            "observations": int(obs),
            "storage_saved_pct": round(100 * (1 - total / obs), 1) if obs else 0.0,
            "by_event_type": {k: int(v) for k, v in by_type.items()},
            "media_bytes": self.media.usage_bytes(),
            "encrypted_media": self.media.encrypted,
            "uptime_s": round(time.time() - self.started_at, 1),
        }

    def search(self, user_id: str, q: str, limit: int = 30) -> dict:
        parser = self.parser(user_id)
        labels = parser.find_items(q.lower())
        now = utcnow()
        with self.db.session() as s:
            like = f"%{q.strip().lower()}%"
            cond = and_(
                Sighting.user_id == user_id,
                or_(
                    Sighting.item.has(Item.label.in_(labels)) if labels else False,
                    func.lower(Sighting.location_text).like(like),
                    func.lower(func.coalesce(Sighting.anchor, "")).like(like),
                    Sighting.camera.has(func.lower(Camera.name).like(like)),
                    Sighting.item.has(func.lower(Item.display_name).like(like)),
                ),
            )
            rows = s.scalars(self._q(s).where(cond).order_by(Sighting.last_seen.desc()).limit(limit)).all()
            return {"query": q, "matched_items": labels, "results": [self.sighting_dict(r, now) for r in rows]}

    # ================================================================== privacy & maintenance
    def delete_sighting(self, user_id: str, sighting_id: int) -> bool:
        with self._write_lock, self.db.session() as s:
            sg = s.scalars(select(Sighting).where(Sighting.id == sighting_id, Sighting.user_id == user_id)).first()
            if sg is None:
                return False
            for p in (sg.snapshot_path, sg.crop_path, sg.thumb_path, *((sg.extra or {}).get("pov_paths") or [])):
                self.media.delete(p)
            item = sg.item
            s.execute(delete(IngestedEvent).where(IngestedEvent.sighting_id == sg.id))
            s.delete(sg)
            s.flush()
            item.sightings_count = max(0, (item.sightings_count or 1) - 1)
            item.last_seen_at = s.scalar(select(func.max(Sighting.last_seen)).where(Sighting.item_id == item.id))
            return True

    def forget_item(self, user_id: str, label: str) -> int:
        with self._write_lock, self.db.session() as s:
            item = s.scalars(select(Item).where(Item.user_id == user_id, Item.label == label)).first()
            if item is None:
                return 0
            rows = s.scalars(select(Sighting).where(Sighting.item_id == item.id)).all()
            ids = [sg.id for sg in rows]
            if ids:
                s.execute(delete(IngestedEvent).where(IngestedEvent.sighting_id.in_(ids)))
            for sg in rows:
                for p in (sg.snapshot_path, sg.crop_path, sg.thumb_path, *((sg.extra or {}).get("pov_paths") or [])):
                    self.media.delete(p)
                s.delete(sg)
            s.delete(item)
            return len(rows)

    def cleanup(self, retention_days: Optional[int] = None, keep_min_per_item: Optional[int] = None) -> dict:
        """Delete images older than the retention period (text memories are kept),
        always keeping the newest N images per item, and remove orphaned files."""
        days = self.settings.retention_days if retention_days is None else retention_days
        keep = self.settings.keep_min_per_item if keep_min_per_item is None else keep_min_per_item
        cutoff = to_db(utcnow() - timedelta(days=days))
        removed = 0
        with self._write_lock, self.db.session() as s:
            referenced = set()
            for item in s.scalars(select(Item)).all():
                rows = s.scalars(select(Sighting).where(Sighting.item_id == item.id).order_by(Sighting.last_seen.desc())).all()
                for idx, sg in enumerate(rows):
                    pov_paths = list((sg.extra or {}).get("pov_paths") or [])
                    paths = [sg.snapshot_path, sg.crop_path, sg.thumb_path, *pov_paths]
                    if idx >= keep and sg.last_seen < cutoff and any(paths):
                        for p in paths:
                            self.media.delete(p)
                        sg.snapshot_path = sg.crop_path = sg.thumb_path = None
                        if pov_paths:
                            ex = dict(sg.extra or {})
                            ex.pop("pov_paths", None)
                            sg.extra = ex
                        removed += 1
                    else:
                        referenced.update(p for p in paths if p)
        orphans = 0
        limit = time.time() - 3600
        for f in self.media.root.rglob("*.jpg*"):
            rel = f.relative_to(self.media.root).as_posix()
            if rel not in referenced and f.stat().st_mtime < limit:
                f.unlink(missing_ok=True)
                orphans += 1
        return {"images_removed_from_sightings": removed, "orphan_files_removed": orphans, "retention_days": days, "kept_per_item": keep}

    def export_rows(self, user_id: str = "default") -> list[dict]:
        rows, _ = self.history(user_id, limit=100000)
        return [
            {
                "id": r["id"],
                "item": r["display_name"],
                "event": r["event_text"],
                "where": r["where_text"],
                "camera": r["camera_name"],
                "first_seen_utc": r["first_seen"],
                "last_seen_utc": r["last_seen"],
                "observations": r["observations"],
                "confidence": r["confidence"],
                "photo": r["snapshot_url"] or "",
            }
            for r in rows
        ]

    def export_csv(self, user_id: str = "default") -> str:
        rows = self.export_rows(user_id)
        buf = io.StringIO()
        fields = ["id", "item", "event", "where", "camera", "first_seen_utc", "last_seen_utc", "observations", "confidence", "photo"]
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()

    # ================================================================== natural language
    def parser(self, user_id: str) -> QueryParser:
        with self.db.session() as s:
            items = {i.label: [i.display_name.lower()] for i in s.scalars(select(Item).where(Item.user_id == user_id)).all()}
            places = [c.name for c in s.scalars(select(Camera).where(Camera.user_id == user_id)).all()]
            anchors = [a for a in s.scalars(select(Sighting.anchor).where(Sighting.user_id == user_id, Sighting.anchor.is_not(None)).distinct()).all() if a]
        return QueryParser(self.tz, items, places, anchors)

    def expand_labels(self, user_id: str, labels: list[str]) -> list[str]:
        """'keys' -> every registered personal item of that category (Car key, House key) + unidentified keys."""
        with self.db.session() as s:
            rows = s.execute(select(Item.label, Item.category).where(Item.user_id == user_id)).all()
        out: list[str] = []
        for lbl in labels:
            instances = [r.label for r in rows if r.category == lbl and r.label != lbl]
            if instances:
                out += instances
                if any(r.label == lbl for r in rows):
                    out.append(lbl)
            else:
                out.append(lbl)
        return list(dict.fromkeys(out))

    def ask(self, user_id: str, question: str, now: Optional[datetime] = None) -> dict:
        from .answers import answer

        now = now or utcnow()
        pq: ParsedQuery = self.parser(user_id).parse(question, now)
        pq.labels = self.expand_labels(user_id, pq.labels)
        with self.db.session() as s:
            result = answer(self, s, user_id, pq, now)
        result["question"] = question
        result["parsed"] = pq.to_dict()
        return result

    def known_labels(self, user_id: str) -> list[str]:
        with self.db.session() as s:
            return [i.label for i in s.scalars(select(Item).where(Item.user_id == user_id)).all()]


__all__ = ["MemoryService", "MediaError", "ITEMS"]
_ = timezone  # re-exported for callers building aware datetimes
