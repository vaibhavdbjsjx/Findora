"""FastAPI service for Findora Vision.

Run standalone:   python -m findora_vision serve            (http://localhost:8002)
Mount in an existing FastAPI backend (Kavya):

    from findora_vision.api import VisionService, create_vision_router
    service = VisionService.from_config()
    app.include_router(create_vision_router(service))     # all routes under /vision

Endpoints
  GET  /vision/health          liveness + model status
  GET  /vision/info            model, vocabulary, hand backend, memory sink stats
  POST /vision/detect          analyse one uploaded photo (multipart field "file")
  WS   /vision/ws              live stream: send JPEG frames, receive results
  GET  /vision/stream.mjpg     annotated live video of the server-side camera
  GET  /vision/camera/state    latest result of the server-side camera
  GET  /vision/events/recent   recent memory events (for dashboards)
  GET  /                       the Findora Vision live console (web UI)
"""

from __future__ import annotations

import asyncio
import base64
import copy
from contextlib import asynccontextmanager
import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import VisionConfig, Zone, load_all_zones, load_zones_for, parse_source, resolve_path, room_zone_key, save_zones
from .contracts import DetectionEvent
from .detector import Detector
from .draw import render
from .enroll import enroll_photos
from .pipeline import FindoraPipeline, FrameResult, build_detector
from .reid import ItemRegistry, build_registry
from .privacy import blur_boxes, encode_jpeg, encode_jpeg_b64
from .sinks import EventSink, HttpSink, JsonlSink, MultiSink
from .sources import VideoSource

log = logging.getLogger("findora.api")
WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def build_sink(cfg: VisionConfig, extra: Optional[EventSink] = None) -> MultiSink:
    sinks: list[EventSink] = [JsonlSink(resolve_path(cfg.memory.jsonl_path))]
    if cfg.memory.enabled and cfg.memory.url:
        sinks.append(HttpSink(cfg.memory.url, cfg.memory.api_key))
    if extra is not None:
        sinks.append(extra)
    return MultiSink(sinks)


class RecordingSink(EventSink):
    """Keeps the most recent events (with a small crop) for the live console feed."""

    def __init__(self, inner: Optional[EventSink], maxlen: int = 40):
        self.inner = inner
        self.recent: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def emit(self, event: DetectionEvent) -> None:
        with self._lock:
            self.recent.appendleft(event_summary(event, with_crop=True))
        if self.inner is not None:
            self.inner.emit(event)

    def stats(self) -> dict:
        return self.inner.stats() if self.inner is not None else {}

    def close(self, timeout: float = 3.0) -> None:
        if self.inner is not None:
            self.inner.close(timeout)


def event_summary(ev: DetectionEvent, with_crop: bool = False) -> dict:
    d = {
        "event_id": ev.event_id,
        "event_type": ev.event_type,
        "label": ev.label,
        "category": ev.category or ev.label,
        "display_name": ev.display_name or ev.label,
        "confidence": round(ev.confidence, 3),
        "location": ev.location.description,
        "anchor": ev.location.anchor,
        "camera_id": ev.camera_id,
        "camera_name": ev.camera_name,
        "timestamp": ev.timestamp.isoformat(),
        "near_hand": ev.near_hand,
    }
    if with_crop and ev.crop_jpeg_b64:
        d["crop_jpeg_b64"] = ev.crop_jpeg_b64
    return d


def decode_image(data: bytes) -> np.ndarray:
    if not data:
        raise ValueError("empty image")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image (send JPEG or PNG)")
    return img


def hud_info(pipeline: FindoraPipeline, result: FrameResult, sink: Optional[EventSink]) -> dict:
    mem = "-"
    if sink is not None:
        for s in sink.stats().get("sinks", []):
            if s.get("type") == "http":
                mem = "connected" if s.get("sent", 0) and not s.get("pending") else ("retrying" if s.get("failed_attempts") else "ready")
    return {
        "camera_name": pipeline.camera_name,
        "fps": pipeline.fps,
        "inference_ms": result.inference_ms,
        "model": pipeline.detector.model_path.stem.replace("findora-", "").upper(),
        "hand_backend": pipeline.hand_backend,
        "memory": mem,
        "hand_only": pipeline.hand_only,
        "low_light": result.low_light,
        "wearable": pipeline.cfg.interaction.wearable,
        "my_items": len(pipeline.registry.items) if pipeline.registry is not None else 0,
    }


def preview_frame(pipeline: FindoraPipeline, frame: np.ndarray, result: FrameResult) -> np.ndarray:
    if pipeline.cfg.privacy.blur_preview and result.faces:
        frame = blur_boxes(frame, [f.box for f in result.faces])
    return frame


class CameraWorker(threading.Thread):
    """Runs the pipeline on a server-side camera and keeps the latest annotated frame."""

    def __init__(self, service: "VisionService", source):
        super().__init__(name="findora-camera-worker", daemon=True)
        self.service = service
        self.source = source
        self.pipeline = service.new_pipeline()
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self.jpeg: Optional[bytes] = None
        self.state: dict = {}
        self.error: Optional[str] = None
        self.seq = 0

    def run(self) -> None:
        cam = self.service.cfg.camera
        while not self._stop_evt.is_set():
            try:
                with VideoSource(self.source, cam.width, cam.height, cam.flip, cam.rotate) as src:
                    self.error = None
                    t_start = time.time()
                    while not self._stop_evt.is_set():
                        ok, frame, ts = src.read(timeout=5.0)
                        if not ok:
                            if src.is_file:  # loop demo videos
                                break
                            continue
                        if src.is_file:
                            ts = t_start + ts
                        result = self.pipeline.process(frame, ts)
                        shown = preview_frame(self.pipeline, frame, result)
                        img = render(shown, result, hud_info(self.pipeline, result, self.service.sink), self.pipeline.recent_events)
                        jpeg = encode_jpeg(img, 80, 1280)
                        with self._lock:
                            self.jpeg = jpeg
                            self.state = result.to_dict()
                            self.seq += 1
                        if src.is_file:
                            time.sleep(max(0.0, 1.0 / (src.file_fps or 30.0) - 0.001))
            except Exception as exc:
                self.error = str(exc)
                log.error("camera worker: %s — retrying in 3s", exc)
                self._stop_evt.wait(3.0)

    def latest(self) -> tuple[Optional[bytes], int]:
        with self._lock:
            return self.jpeg, self.seq

    def snapshot_state(self) -> dict:
        with self._lock:
            return dict(self.state)

    def stop(self) -> None:
        self._stop_evt.set()


class VisionService:
    """Shared resources: one detector + one event sink for every client."""

    def __init__(self, cfg: VisionConfig, detector: Optional[Detector] = None, sink: Optional[EventSink] = None):
        self.cfg = cfg
        self.detector = detector or build_detector(cfg, "live")
        self._photo_detector: Optional[Detector] = detector
        self.sink = RecordingSink(sink if sink is not None else build_sink(cfg))
        self.registry: Optional[ItemRegistry] = build_registry(cfg, resolve_path)
        self._image_pipeline: Optional[FindoraPipeline] = None
        self._image_lock = threading.Lock()
        self.camera: Optional[CameraWorker] = None
        self.started_at = time.time()
        self.sessions = 0

    @classmethod
    def from_config(cls, path: Optional[str] = None, **overrides) -> "VisionService":
        cfg = VisionConfig.load(path)
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cls(cfg)

    @property
    def photo_detector(self) -> Detector:
        if self._photo_detector is None:
            self._photo_detector = build_detector(self.cfg, "photo")
        return self._photo_detector

    def new_pipeline(self, camera_id: Optional[str] = None, camera_name: Optional[str] = None, user_id: Optional[str] = None, hand_only: Optional[bool] = None, detector: Optional[Detector] = None) -> FindoraPipeline:
        cfg = copy.deepcopy(self.cfg)
        if hand_only is not None:
            cfg.interaction.hand_only = hand_only
        return FindoraPipeline(cfg, detector=detector or self.detector, sink=self.sink, camera_id=camera_id, camera_name=camera_name, user_id=user_id, registry=self.registry)

    def image_pipeline(self) -> FindoraPipeline:
        if self._image_pipeline is None:
            self._image_pipeline = self.new_pipeline(detector=self.photo_detector)
        return self._image_pipeline

    def start_camera(self, source) -> None:
        if self.camera is None:
            self.camera = CameraWorker(self, parse_source(source))
            self.camera.start()

    def close(self) -> None:
        if self.camera is not None:
            self.camera.stop()
        if self._image_pipeline is not None:
            self._image_pipeline.close()
        self.sink.close()


def create_vision_router(service: VisionService, prefix: str = "/vision") -> APIRouter:
    r = APIRouter(prefix=prefix, tags=["vision"])

    @r.get("/health")
    def health():
        return {"status": "ok", "service": "findora-vision", "version": __version__, "model": service.detector.model_path.name, "uptime_s": round(time.time() - service.started_at, 1)}

    @r.get("/info")
    def info():
        p = service.image_pipeline()
        return {
            "version": __version__,
            "detector": service.detector.info(),
            "hand_backend": p.hand_backend,
            "hand_zoom": service.cfg.detection.hand_zoom,
            "hand_only_default": service.cfg.interaction.hand_only,
            "camera": {"running": service.camera is not None, "source": str(service.camera.source) if service.camera else None, "error": service.camera.error if service.camera else None},
            "memory": service.sink.stats(),
            "live_sessions": service.sessions,
            "my_items": {
                "enabled": bool(service.registry and service.registry.embedder),
                "count": len(service.registry.items) if service.registry else 0,
            },
            "zones": [z.model_dump() for z in service.cfg.camera.zones],
        }

    @r.post("/detect")
    async def detect(
        request: Request,
        file: UploadFile = File(..., description="JPEG/PNG photo"),
        camera_id: Optional[str] = Form(None),
        camera_name: Optional[str] = Form(None),
        user_id: Optional[str] = Form(None),
        annotate: bool = Form(True),
        emit_events: bool = Form(False, description="also store the found items in Findora Memory"),
        hand_only: bool = Form(False, description="only report items that are in a hand"),
        include_images: bool = Form(False, description="include event snapshots (base64) in the response"),
        only_registered: Optional[bool] = Form(None, description="only remember items that match one of your registered items"),
        gps_lat: Optional[float] = Form(None, description="device latitude when the photo was taken (optional)"),
        gps_lon: Optional[float] = Form(None, description="device longitude (optional)"),
        gps_accuracy_m: Optional[float] = Form(None, description="GPS accuracy in metres (optional)"),
        look_for: Optional[str] = Form(None, description="comma separated categories to report, e.g. keys,wallet,phone"),
    ):
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "image too large (max 15 MB)")
        try:
            frame = decode_image(data)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        def work():
            with service._image_lock:
                p = service.image_pipeline()
                p.camera_name = camera_name or service.cfg.camera.camera_name
                p.camera_id = camera_id or room_zone_key(p.camera_name, service.cfg.camera.camera_id)
                p.refresh_zones()
                # A host app with logins (FindoraAI backend) puts the signed-in user in the scope; it wins over the form.
                p.user_id = request.scope.get("auth_user") or user_id or service.cfg.memory.user_id
                p.set_gps({"lat": gps_lat, "lon": gps_lon, "accuracy_m": gps_accuracy_m} if gps_lat is not None and gps_lon is not None else None)
                default_look_for = list(p.cfg.detection.look_for)
                if look_for is not None:
                    p.set_look_for(look_for)
                try:
                    res = p.detect_image(frame, emit=emit_events, hand_only=hand_only, only_registered=only_registered)
                finally:
                    # the photo pipeline is shared between users: never keep a position or someone's choices
                    p.set_gps(None)
                    p.cfg.detection.look_for = default_look_for
                out = res.to_dict(include_event_images=include_images)
                if annotate:
                    shown = preview_frame(p, frame, res)
                    out["annotated_jpeg_b64"] = encode_jpeg_b64(render(shown, res, None, ()), 85, 1600)
                return out

        return await run_in_threadpool(work)

    @r.websocket("/ws")
    async def ws_stream(
        websocket: WebSocket,
        camera_id: str = Query("browser-cam"),
        camera_name: str = Query("Phone Camera"),
        user_id: Optional[str] = Query(None),
        hand_only: Optional[bool] = Query(None),
        annotate: bool = Query(False),
        wearable: Optional[bool] = Query(None),
        only_registered: Optional[bool] = Query(None),
        look_for: Optional[str] = Query(None),
    ):
        await websocket.accept()
        auto_cam_id = camera_id == "browser-cam"
        init_name = "Collar Cam" if wearable else camera_name
        init_cid = "wearable-cam" if (auto_cam_id and wearable) else (room_zone_key(init_name, camera_id) if auto_cam_id else camera_id)
        pipeline = await run_in_threadpool(service.new_pipeline, init_cid, init_name, user_id, hand_only)
        if wearable is not None:
            pipeline.cfg.interaction.wearable = bool(wearable)
            pipeline.refresh_zones()
        if only_registered is not None:
            pipeline.set_only_registered(only_registered)
        if look_for is not None:
            pipeline.set_look_for(look_for)
        service.sessions += 1
        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data is None and msg.get("text"):
                    try:
                        payload = json.loads(msg["text"])
                    except json.JSONDecodeError:
                        await websocket.send_json({"type": "error", "message": "invalid JSON"})
                        continue
                    if payload.get("type") == "config":
                        if "hand_only" in payload:
                            pipeline.set_hand_only(bool(payload["hand_only"]))
                        if "wearable" in payload:
                            pipeline.cfg.interaction.wearable = bool(payload["wearable"])
                            pipeline.refresh_zones()
                        if "only_registered" in payload:
                            pipeline.set_only_registered(bool(payload["only_registered"]))
                        if "look_for" in payload:
                            pipeline.set_look_for(payload["look_for"])
                        if "gps" in payload:  # {"lat", "lon", "accuracy_m"} or null to stop sending the position
                            pipeline.set_gps(payload["gps"])
                        if payload.get("camera_name"):
                            pipeline.camera_name = str(payload["camera_name"])[:64]
                        if auto_cam_id:
                            if pipeline.cfg.interaction.wearable:
                                pipeline.camera_id = "wearable-cam"
                                pipeline.camera_name = "Collar Cam"
                            else:
                                pipeline.camera_id = room_zone_key(pipeline.camera_name, "browser-cam")
                        pipeline.refresh_zones()
                        await websocket.send_json({"type": "config_ok", "hand_only": pipeline.hand_only, "wearable": pipeline.cfg.interaction.wearable,
                                                   "only_registered": pipeline.cfg.my_items.only_registered, "look_for": pipeline.cfg.detection.look_for,
                                                   "camera_name": pipeline.camera_name})
                        continue
                    if payload.get("type") == "reset":
                        pipeline.reset()
                        continue
                    img_b64 = payload.get("image", "")
                    if "," in img_b64[:64]:
                        img_b64 = img_b64.split(",", 1)[1]
                    try:
                        data = base64.b64decode(img_b64)
                    except Exception:
                        data = b""
                try:
                    frame = decode_image(data or b"")
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                    continue

                def work():
                    res = pipeline.process(frame)
                    out = res.to_dict(include_event_images=False)
                    for ev_out, ev in zip(out["events"], res.events):
                        ev_out["crop_jpeg_b64"] = ev.crop_jpeg_b64  # small close-up for the live feed
                    out["fps"] = round(pipeline.fps, 1)
                    out["hand_backend"] = pipeline.hand_backend
                    if annotate:
                        shown = preview_frame(pipeline, frame, res)
                        out["annotated_jpeg_b64"] = encode_jpeg_b64(render(shown, res, hud_info(pipeline, res, service.sink), pipeline.recent_events), 80, 1280)
                    return out

                out = await run_in_threadpool(work)
                out["type"] = "result"
                await websocket.send_json(out)
        except WebSocketDisconnect:
            pass
        finally:
            service.sessions = max(0, service.sessions - 1)
            await run_in_threadpool(pipeline.close)

    # ------------------------------------------------------------------ My Items (personal item registration)
    def _registry() -> ItemRegistry:
        if service.registry is None or service.registry.embedder is None:
            raise HTTPException(503, "personal item recognition is not available (models/item_embedder.onnx missing or my_items.enabled=false)")
        return service.registry

    async def _read_images(files: list[UploadFile]) -> list[tuple[str, np.ndarray]]:
        if not files:
            raise HTTPException(422, "add at least one photo")
        if len(files) > 12:
            raise HTTPException(422, "at most 12 photos at once")
        out = []
        for f in files:
            data = await f.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{f.filename}: image too large")
            try:
                out.append((f.filename or "photo", decode_image(data)))
            except ValueError:
                out.append((f.filename or "photo", None))
        return out

    @r.get("/items")
    def list_items():
        reg = service.registry
        return {
            "enabled": bool(reg and reg.embedder),
            "categories": service.detector.labels_of_kind("target"),
            "items": reg.list() if reg else [],
        }

    @r.post("/items", status_code=201)
    async def add_item(name: str = Form(..., min_length=1, max_length=48), category: str = Form(...), files: list[UploadFile] = File(...),
                       any_object: bool = Form(False, description="the photos show only this item: use them even if the detector calls it something else")):
        """Register one of YOUR items (e.g. name="Car key", category="keys") from 1-12 photos of it."""
        reg = _registry()
        images = await _read_images(files)

        def work():
            try:
                item, accepted, rejected = enroll_photos(reg, service.photo_detector, name, category.strip().lower(), images, any_object=any_object)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return {"item": item.public(), "accepted": accepted, "rejected": rejected}

        return await run_in_threadpool(work)

    @r.post("/items/{item_id}/views")
    async def add_views(item_id: str, files: list[UploadFile] = File(...), any_object: bool = Form(False)):
        """Add more photos to a registered item (improves recognition from new angles)."""
        reg = _registry()
        if item_id not in reg.items:
            raise HTTPException(404, "unknown item")
        images = await _read_images(files)

        def work():
            try:
                item, accepted, rejected = enroll_photos(reg, service.photo_detector, reg.items[item_id].name, reg.items[item_id].category, images,
                                                         item_id=item_id, any_object=any_object)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return {"item": item.public(), "accepted": accepted, "rejected": rejected}

        return await run_in_threadpool(work)

    @r.delete("/items/{item_id}")
    def delete_item(item_id: str):
        if not _registry().remove(item_id):
            raise HTTPException(404, "unknown item")
        return {"deleted": item_id}

    @r.get("/items/{item_id}/photo")
    def item_photo(item_id: str):
        p = _registry().photo_path(item_id)
        if p is None or not p.exists():
            raise HTTPException(404, "no photo")
        return FileResponse(p, media_type="image/jpeg")

    @r.get("/stream.mjpg")
    async def stream():
        if service.camera is None:
            raise HTTPException(404, "No server camera running. Start with:  python -m findora_vision serve --source 0")
        boundary = "findoraframe"

        async def gen():
            last = -1
            while True:
                jpeg, seq = service.camera.latest()
                if jpeg is not None and seq != last:
                    last = seq
                    yield (f"--{boundary}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n").encode() + jpeg + b"\r\n"
                await asyncio.sleep(0.02)

        return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")

    @r.get("/camera/state")
    def camera_state():
        if service.camera is None:
            raise HTTPException(404, "No server camera running")
        st = service.camera.snapshot_state()
        st["fps"] = round(service.camera.pipeline.fps, 1)
        st["error"] = service.camera.error
        return st

    @r.get("/events/recent")
    def recent(limit: int = Query(20, ge=1, le=40), with_images: bool = Query(True)):
        items = list(service.sink.recent)[:limit]
        if not with_images:
            items = [{k: v for k, v in e.items() if k != "crop_jpeg_b64"} for e in items]
        return {"events": items}

    # ------------------------------------------------------------------ Named spots / tables per room
    @r.get("/zones")
    def list_zones(camera_name: Optional[str] = None, camera_id: Optional[str] = None):
        key = room_zone_key(camera_name, camera_id or service.cfg.camera.camera_id)
        all_map = {k: [z.model_dump() for z in zs] for k, zs in load_all_zones().items()}
        zones = [z.model_dump() for z in load_zones_for(camera_id or service.cfg.camera.camera_id, camera_name)]
        return {"key": key, "zones": zones, "all_rooms": all_map}

    @r.post("/zones", status_code=201)
    def save_zone(payload: dict):
        name = str(payload.get("name") or "").strip()[:40]
        box = payload.get("box")
        relation = str(payload.get("relation") or "on").strip().lower()
        if relation not in ("on", "in", "near", "at"):
            relation = "on"
        if not name or not isinstance(box, list) or len(box) != 4:
            raise HTTPException(422, "Provide spot name and [x1, y1, x2, y2] box coordinates")
        vals = [max(0.0, min(1.0, float(v))) for v in box]
        if vals[2] <= vals[0] or vals[3] <= vals[1]:
            raise HTTPException(422, "Box width and height must be positive")
        cam_id = payload.get("camera_id") or service.cfg.camera.camera_id
        cam_name = payload.get("camera_name")
        key = room_zone_key(cam_name, cam_id)
        existing = [z for z in load_all_zones().get(key, []) if z.name.lower() != name.lower()]
        existing.append(Zone(name=name, box=vals, relation=relation))
        save_zones(key, existing)
        if service._image_pipeline is not None:
            service._image_pipeline.refresh_zones()
        return {"key": key, "zones": [z.model_dump() for z in existing]}

    @r.delete("/zones")
    def delete_zone(index: int = Query(..., ge=0), camera_name: Optional[str] = None, camera_id: Optional[str] = None, key: Optional[str] = None):
        target_key = key or room_zone_key(camera_name, camera_id or service.cfg.camera.camera_id)
        existing = list(load_all_zones().get(target_key, []))
        if index >= len(existing):
            raise HTTPException(404, "spot not found")
        existing.pop(index)
        save_zones(target_key, existing)
        if service._image_pipeline is not None:
            service._image_pipeline.refresh_zones()
        return {"key": target_key, "zones": [z.model_dump() for z in existing]}

    return r


def create_app(cfg: Optional[VisionConfig] = None, source=None, service: Optional[VisionService] = None) -> FastAPI:
    cfg = cfg or VisionConfig.load()
    svc = service or VisionService(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if source is not None:
            svc.start_camera(source)
        yield
        svc.close()

    app = FastAPI(title="Findora Vision", version=__version__, description="Real-time open-vocabulary object & hand interaction engine for FindoraAI", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=cfg.server.cors_origins, allow_methods=["*"], allow_headers=["*"])
    app.include_router(create_vision_router(svc))
    app.state.vision = svc

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
    def console():
        return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))

    @app.exception_handler(Exception)
    async def _unhandled(request, exc):  # pragma: no cover
        log.exception("unhandled error: %s", exc)
        return JSONResponse({"detail": "internal error", "error": str(exc)}, status_code=500)

    return app
