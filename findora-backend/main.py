"""FindoraAI backend — one FastAPI app that connects everything.

    /auth/*     login (users stored in PostgreSQL)
    /vision/*   Findora Vision  (YOLOE-26 + MediaPipe, live WebSocket + photo detect)
    /memory/*   Findora Memory  (sightings, "where are my keys?" answers) — stored in PostgreSQL
    /upload, /detect, /history, /search, /uploads   original Object Finder routes (detected_objects table)

Every event Vision produces goes straight into Memory and is also copied into detected_objects.

Run:  venv\\Scripts\\python -m uvicorn main:app --host 0.0.0.0 --port 8000
"""
import base64
import hashlib
import hmac
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

import auth
from database import Base, engine, get_db, SessionLocal, DATABASE_URL
from models import DetectedObject, User

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
DUPLICATE_WINDOW_SECONDS = 30   # don't save the same object again within this time

Base.metadata.create_all(bind=engine)
UPLOAD_DIR.mkdir(exist_ok=True)

# Findora Memory uses the same PostgreSQL database (its own tables: items, cameras, sightings, ...)
os.environ.setdefault("FINDORA_DB_URL", DATABASE_URL)

# Where photos, registered My Items and the event log are kept. Default: inside each package folder.
# On a cloud host set FINDORA_DATA_DIR to its persistent disk (Hugging Face: /data), otherwise these
# files are lost whenever the server restarts.
DATA_DIR = Path(os.environ["FINDORA_DATA_DIR"]) if os.getenv("FINDORA_DATA_DIR") else None
if DATA_DIR:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("FINDORA_MEDIA_DIR", str(DATA_DIR / "media"))

from findora_memory.api import create_memory_router                      # noqa: E402
from findora_memory.contracts import DetectionEvent as MemoryEvent        # noqa: E402
from findora_memory.service import MemoryService                          # noqa: E402
from findora_vision.api import VisionService, create_vision_router        # noqa: E402
from findora_vision.config import VisionConfig, resolve_path              # noqa: E402
from findora_vision.sinks import CallbackSink, JsonlSink, MultiSink       # noqa: E402

app = FastAPI(title="FindoraAI Backend")

# Allow the React app (laptop or phone) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Saved images are viewable at http://<ip>:8000/uploads/<file>.jpg
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


# ---------- helpers ----------
def save_image(data: bytes) -> str:
    name = f"{uuid.uuid4().hex}.jpg"
    (UPLOAD_DIR / name).write_bytes(data)
    return f"uploads/{name}"


def is_duplicate(db: Session, name: str) -> bool:
    since = datetime.now() - timedelta(seconds=DUPLICATE_WINDOW_SECONDS)
    return db.query(DetectedObject).filter(
        DetectedObject.object_name == name,
        DetectedObject.timestamp > since,
    ).first() is not None


def to_dict(r: DetectedObject) -> dict:
    return {
        "id": r.id,
        "object_name": r.object_name,
        "confidence": r.confidence,
        "image_url": "/" + r.image_path.replace("\\", "/"),
        "timestamp": r.timestamp.isoformat(),
    }


# ---------- Vision + Memory ----------
memory = MemoryService()


def mirror_to_detected_objects(ev) -> None:
    """Copy a Vision event into Kavya's detected_objects table (image + name + time)."""
    img_b64 = ev.snapshot_jpeg_b64 or ev.crop_jpeg_b64
    if not img_b64 or ev.event_type not in ("put_down", "seen"):
        return
    name = (ev.category or ev.label).lower()
    db = SessionLocal()
    try:
        if not is_duplicate(db, name):
            db.add(DetectedObject(object_name=name, image_path=save_image(base64.b64decode(img_b64)),
                                  confidence=ev.confidence))
            db.commit()
    finally:
        db.close()


def on_vision_event(ev) -> None:
    try:
        memory.ingest(MemoryEvent.model_validate(ev.model_dump()))
    except Exception as e:
        print(f"[backend] memory.ingest failed for {ev.event_type} ({ev.label}): {e}")
        raise
    try:
        mirror_to_detected_objects(ev)
    except Exception as e:  # the mirror must never break Memory ingestion
        print(f"[backend] could not mirror event to detected_objects: {e}")


vision_cfg = VisionConfig.load()
vision_cfg.memory.enabled = False   # events go straight into the memory service (no HTTP hop)
if DATA_DIR:
    vision_cfg.my_items.registry_path = str(DATA_DIR / "my_items.json")
    vision_cfg.memory.jsonl_path = str(DATA_DIR / "events.jsonl")
vision = VisionService(
    vision_cfg,
    sink=MultiSink([
        JsonlSink(resolve_path(vision_cfg.memory.jsonl_path)),
        CallbackSink(on_vision_event),
    ]),
)
_target_classes = ", ".join(f"{c.index}:{c.label}" for c in vision.detector.classes if c.kind == "target")
print(
    f"[backend] Vision model loaded: {vision.detector.model_path.resolve()} | "
    f"providers={vision.detector.providers} | targets=[{_target_classes}] | "
    f"look_for={vision_cfg.detection.look_for}"
)

app.include_router(create_memory_router(memory))   # /memory/*
app.include_router(create_vision_router(vision))   # /vision/*
app.add_middleware(auth.AuthMiddleware)           # login required for /memory and /vision (see auth.py)


# ---------- auth ----------
# Login sets an HttpOnly session cookie (see auth.py). AuthMiddleware then protects /memory and /vision.
SIGNUP_CODE = os.getenv("SIGNUP_CODE", "").strip()  # if set, new accounts need this invite code


class LoginIn(BaseModel):
    username: str
    password: str
    invite_code: str | None = None


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def _clean(body: LoginIn) -> str:
    username = body.username.strip().lower()
    if not username or not body.password:
        raise HTTPException(400, "Username and password are required")
    return username


def _start_session(request: Request, response: Response, user: User) -> dict:
    response.set_cookie(
        auth.COOKIE, auth.make_token(user.username), max_age=auth.SESSION_DAYS * 86400,
        httponly=True, samesite="lax", path="/",
        secure=auth.is_https(request.scope["headers"], request.url.scheme),
    )
    return {"user_id": user.username, "username": user.username}


@app.get("/auth/config")
def auth_config():
    """What the login page needs to know (no secrets)."""
    return {"invite_required": bool(SIGNUP_CODE)}


@app.post("/auth/signup", status_code=201)
def signup(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    """Create a new account (and log in)."""
    if SIGNUP_CODE and not hmac.compare_digest((body.invite_code or "").strip(), SIGNUP_CODE):
        raise HTTPException(403, "Wrong invite code. Ask the owner of this FindOra for it.")
    username = _clean(body)
    if not (3 <= len(username) <= 64) or not all(c.isalnum() or c in "._- " for c in username):
        raise HTTPException(400, "Username must be 3-64 characters (letters, numbers, space . _ -)")
    if len(body.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters")
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(409, "That username is taken — log in instead")
    salt = os.urandom(16)
    user = User(username=username, salt=salt.hex(), password_hash=_hash(body.password, salt))
    db.add(user)
    db.commit()
    db.refresh(user)
    return _start_session(request, response, user)


@app.post("/auth/login")
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    """Log in to an existing account."""
    username = _clean(body)
    if auth.too_many_failures(username):
        raise HTTPException(429, "Too many wrong attempts. Wait 10 minutes and try again.")
    user = db.query(User).filter(User.username == username).first()
    if user is None or not hmac.compare_digest(user.password_hash, _hash(body.password, bytes.fromhex(user.salt))):
        auth.record_failure(username)
        # Same message for both cases, so the login form can't be used to find out which usernames exist.
        raise HTTPException(401, "Wrong username or password")
    auth.clear_failures(username)
    return _start_session(request, response, user)


@app.post("/auth/logout")
def logout(response: Response):
    response.delete_cookie(auth.COOKIE, path="/")
    return {"ok": True}


def _public_ws_base() -> str | None:
    """Where browsers should open the live camera WebSocket when the web app is hosted elsewhere.
    PUBLIC_BACKEND_URL (e.g. https://findora.example.com), or on Hugging Face the Space's own SPACE_HOST.
    None = same address as the web app (local use, `npm run share`)."""
    url = os.getenv("PUBLIC_BACKEND_URL", "").strip().rstrip("/")
    if not url and os.getenv("SPACE_HOST"):
        url = "https://" + os.environ["SPACE_HOST"].strip()
    if not url:
        return None
    return "wss://" + url.split("://", 1)[1] if url.startswith("https://") else "ws://" + url.split("://", 1)[-1]


@app.get("/auth/ws-ticket")
def ws_ticket(request: Request):
    """Short-lived ticket (2 minutes) to open the live camera directly on this backend."""
    user = auth.read_token(request.cookies.get(auth.COOKIE))
    if not user:
        raise HTTPException(401, "Please log in")
    return {"ticket": auth.make_token(user, purpose="ws", seconds=auth.WS_TICKET_SECONDS), "ws_base": _public_ws_base()}


@app.get("/auth/me")
def me(request: Request):
    """The logged-in user, or 401 if the session is missing or expired."""
    user = auth.read_token(request.cookies.get(auth.COOKIE))
    if not user:
        raise HTTPException(401, "Please log in")
    return {"user_id": user, "username": user}


# ---------- original Object Finder routes ----------
@app.get("/")
def health():
    return {"status": "ok", "service": "FindoraAI", "vision": "/vision/health",
            "memory": "/memory/health", "docs": "/docs"}


@app.post("/upload")
async def upload(object_name: str = Form(...),
                 image: UploadFile = File(...),
                 confidence: float | None = Form(None),
                 db: Session = Depends(get_db)):
    """Store object name + image + timestamp (used by the ML script or for manual tests)."""
    if not (image.content_type or "").startswith("image/"):
        raise HTTPException(400, "File must be an image")
    name = object_name.strip().lower()
    if is_duplicate(db, name):
        return {"saved": False, "message": f"{name} already saved in the last {DUPLICATE_WINDOW_SECONDS}s"}

    record = DetectedObject(object_name=name, image_path=save_image(await image.read()),
                            confidence=confidence)
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"saved": True, **to_dict(record)}


@app.post("/detect")
async def detect_api(image: UploadFile = File(...), hand_only: bool = Form(True), db: Session = Depends(get_db)):
    """Single-frame detection route powered by Findora Vision (YOLOE-26 + MediaPipe)."""
    from detector import detect, use_vision_service   # imported here so the other routes work without ML packages

    use_vision_service(vision)
    data = await image.read()
    try:
        dets, w, h = detect(data, hand_only=hand_only)
    except ValueError as e:
        raise HTTPException(400, str(e))

    image_path = None
    for d in dets:
        if not is_duplicate(db, d["name"]):
            image_path = image_path or save_image(data)   # one file per frame
            db.add(DetectedObject(object_name=d["name"], image_path=image_path,
                                  confidence=d["conf"]))
    db.commit()
    return {"width": w, "height": h, "detections": dets}


@app.get("/history")
def history(object_name: str | None = None, limit: int = 100,
            db: Session = Depends(get_db)):
    """All detections, newest first. Optional ?object_name=keys filter."""
    q = db.query(DetectedObject)
    if object_name:
        q = q.filter(DetectedObject.object_name == object_name.lower())
    rows = q.order_by(DetectedObject.timestamp.desc()).limit(limit).all()
    return [to_dict(r) for r in rows]


@app.get("/search/{object_name}")
def search(object_name: str, db: Session = Depends(get_db)):
    """'Where are my keys?' -> last detection image and time."""
    r = (db.query(DetectedObject)
           .filter(DetectedObject.object_name == object_name.lower())
           .order_by(DetectedObject.timestamp.desc())
           .first())
    if not r:
        raise HTTPException(404, f"No record of {object_name} found")
    d = to_dict(r)
    return {"object_name": d["object_name"], "image_url": d["image_url"],
            "last_seen": d["timestamp"], "confidence": d["confidence"]}


@app.delete("/history/{record_id}")
def delete_record(record_id: int, db: Session = Depends(get_db)):
    r = db.get(DetectedObject, record_id)
    if not r:
        raise HTTPException(404, "Record not found")
    still_used = db.query(DetectedObject).filter(
        DetectedObject.image_path == r.image_path, DetectedObject.id != r.id).first()
    path = BASE_DIR / r.image_path
    if not still_used and path.exists():
        path.unlink()
    db.delete(r)
    db.commit()
    return {"deleted": record_id}
