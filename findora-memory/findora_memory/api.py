"""Findora Memory REST API.

Standalone:   python -m findora_memory serve          -> http://localhost:8001 (dashboard) + /docs
Inside Kavya's FastAPI backend:

    from findora_memory.api import create_memory_router
    from findora_memory.service import MemoryService
    memory = MemoryService()                      # reads FINDORA_* settings / .env
    app.include_router(create_memory_router(memory))   # all routes under /memory

User accounts: pass the logged-in user's id in the header  X-User-Id  (or ?user_id=);
every memory is stored and queried per user. Defaults to "default".
"""

from __future__ import annotations

import json
import logging
import mimetypes
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from . import __version__
from .contracts import DetectionEvent
from .media import MediaError
from .service import MemoryService

log = logging.getLogger("findora.memory.api")
STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD = 12 * 1024 * 1024


class AskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=300, examples=["Where did I leave my keys?"])


def create_memory_router(service: MemoryService, prefix: str = "/memory") -> APIRouter:
    service.settings.url_prefix = prefix
    r = APIRouter(prefix=prefix, tags=["memory"])

    def user(x_user_id: Optional[str] = Header(None), user_id: Optional[str] = Query(None)) -> str:
        u = (x_user_id or user_id or "default").strip()[:64]
        return u or "default"

    def require_key(x_api_key: Optional[str] = Header(None)) -> None:
        if service.settings.api_key and x_api_key != service.settings.api_key:
            raise HTTPException(401, "missing or wrong X-API-Key")

    def _ingest(ev: DetectionEvent, snapshot: Optional[bytes] = None, crop: Optional[bytes] = None) -> dict:
        try:
            return service.ingest(ev, snapshot, crop)
        except MediaError as exc:
            raise HTTPException(422, str(exc)) from exc

    # ------------------------------------------------------------------ health
    @r.get("/health")
    def health():
        return {"status": "ok", "service": "findora-memory", "version": __version__}

    # ------------------------------------------------------------------ ingest
    @r.post("/events", status_code=201, dependencies=[Depends(require_key)])
    async def post_event(event: DetectionEvent, x_user_id: Optional[str] = Header(None)):
        """Store one DetectionEvent (JSON, images as base64). Idempotent on event_id."""
        if x_user_id and event.user_id == "default":
            event.user_id = x_user_id[:64]
        return await run_in_threadpool(_ingest, event)

    @r.post("/events/batch", status_code=201, dependencies=[Depends(require_key)])
    async def post_batch(events: list[DetectionEvent] = Body(..., max_length=200)):
        return {"results": [await run_in_threadpool(_ingest, ev) for ev in events]}

    @r.post("/events/upload", status_code=201, dependencies=[Depends(require_key)])
    async def post_upload(
        event: str = Form(..., description="DetectionEvent as JSON text"),
        snapshot: Optional[UploadFile] = File(None),
        crop: Optional[UploadFile] = File(None),
    ):
        """Multipart variant: event JSON + image files (handy for Kavya's upload API)."""
        try:
            ev = DetectionEvent.model_validate(json.loads(event))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(422, f"invalid event: {exc}") from exc
        snap = await snapshot.read(MAX_UPLOAD + 1) if snapshot else None
        cr = await crop.read(MAX_UPLOAD + 1) if crop else None
        if (snap and len(snap) > MAX_UPLOAD) or (cr and len(cr) > MAX_UPLOAD):
            raise HTTPException(413, "image too large")
        return await run_in_threadpool(_ingest, ev, snap, cr)

    # ------------------------------------------------------------------ items
    @r.get("/items")
    def items(u: str = Depends(user)):
        return {"items": service.list_items(u)}

    @r.get("/items/{label}")
    def item(label: str, u: str = Depends(user)):
        d = service.item_detail(u, label.lower())
        if d is None:
            raise HTTPException(404, f"no memories of '{label}' yet")
        return d

    @r.get("/items/{label}/last-seen")
    def last_seen(label: str, u: str = Depends(user)):
        d = service.last_seen(u, label.lower())
        if d is None:
            raise HTTPException(404, f"'{label}' has not been seen yet")
        return d

    @r.get("/items/{label}/history")
    def item_history(label: str, start: Optional[datetime] = None, end: Optional[datetime] = None, camera: Optional[str] = None, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), u: str = Depends(user)):
        rows, total = service.history(u, label.lower(), start, end, camera, None, limit, offset)
        return {"total": total, "limit": limit, "offset": offset, "results": rows}

    @r.delete("/items/{label}", dependencies=[Depends(require_key)])
    def forget(label: str, u: str = Depends(user)):
        """Privacy: permanently forget an item and all its memories and photos."""
        n = service.forget_item(u, label.lower())
        if not n:
            raise HTTPException(404, f"nothing stored for '{label}'")
        return {"deleted_sightings": n}

    # ------------------------------------------------------------------ sightings / timeline
    @r.get("/sightings")
    def sightings(label: Optional[str] = None, camera: Optional[str] = None, event_type: Optional[str] = Query(None, pattern="^(seen|picked_up|put_down|carried_away)$"), start: Optional[datetime] = None, end: Optional[datetime] = None, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), u: str = Depends(user)):
        rows, total = service.history(u, label.lower() if label else None, start, end, camera, [event_type] if event_type else None, limit, offset)
        return {"total": total, "limit": limit, "offset": offset, "results": rows}

    @r.get("/sightings/{sighting_id}")
    def sighting(sighting_id: int, u: str = Depends(user)):
        d = service.get_sighting(u, sighting_id)
        if d is None:
            raise HTTPException(404, "not found")
        return d

    @r.delete("/sightings/{sighting_id}", dependencies=[Depends(require_key)])
    def delete_sighting(sighting_id: int, u: str = Depends(user)):
        if not service.delete_sighting(u, sighting_id):
            raise HTTPException(404, "not found")
        return {"deleted": sighting_id}

    # ------------------------------------------------------------------ search & ask
    @r.get("/search")
    def search(q: str = Query(..., min_length=1, max_length=100), u: str = Depends(user)):
        return service.search(u, q)

    @r.post("/ask")
    async def ask(body: AskBody, u: str = Depends(user)):
        """Natural-language question, e.g. {"question": "Where did I leave my keys?"}"""
        return await run_in_threadpool(service.ask, u, body.question)

    @r.get("/ask")
    async def ask_get(q: str = Query(..., min_length=1, max_length=300), u: str = Depends(user)):
        return await run_in_threadpool(service.ask, u, q)

    # ------------------------------------------------------------------ misc
    @r.get("/cameras")
    def cameras(u: str = Depends(user)):
        return {"cameras": service.cameras(u)}

    @r.get("/journey")
    def journey(u: str = Depends(user)):
        return service.home_journey(u)

    @r.get("/stats")
    def stats(u: str = Depends(user)):
        return service.stats(u)

    @r.get("/media/{path:path}")
    def media(path: str):
        try:
            data = service.media.load(path)
        except FileNotFoundError:
            raise HTTPException(404, "image not found")
        except MediaError as exc:
            raise HTTPException(400, str(exc))
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @r.post("/maintenance/cleanup", dependencies=[Depends(require_key)])
    def cleanup(retention_days: Optional[int] = Query(None, ge=0), keep_min: Optional[int] = Query(None, ge=0)):
        return service.cleanup(retention_days, keep_min)

    @r.get("/export.csv", response_class=PlainTextResponse)
    def export_csv(u: str = Depends(user)):
        return PlainTextResponse(service.export_csv(u), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="findora_memories.csv"'})

    @r.get("/export.json")
    def export_json(u: str = Depends(user)):
        return {"memories": service.export_rows(u)}

    return r


def create_app(service: Optional[MemoryService] = None) -> FastAPI:
    svc = service or MemoryService()
    app = FastAPI(title="Findora Memory", version=__version__, description="Object memory database, search and natural-language recall for FindoraAI")
    app.add_middleware(CORSMiddleware, allow_origins=svc.settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.include_router(create_memory_router(svc))
    app.state.memory = svc

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @app.exception_handler(Exception)
    async def _unhandled(request, exc):  # pragma: no cover
        log.exception("unhandled error: %s", exc)
        return JSONResponse({"detail": "internal error", "error": str(exc)}, status_code=500)

    return app


_ = mimetypes  # kept for callers that serve other media types
