# FindoraAI — how the four parts fit together

This file is identical in both zips (`findora-vision` and `findora-memory`).

```
 ┌────────────────────┐   photo / live frames    ┌──────────────────────────┐
 │  Vinutha           │ ───────────────────────► │  Kavana — Findora Vision │
 │  React frontend    │ ◄─── boxes, items ────── │  :8002  /vision/*        │
 │  (login, camera,   │                          │  YOLOE-26 + MediaPipe    │
 │   history pages)   │                          └────────────┬─────────────┘
 │                    │                                       │ DetectionEvent (JSON)
 │                    │   questions, history,                 │ picked_up / put_down /
 │                    │   last image + time                   ▼ carried_away / seen
 │                    │ ───────────────────────► ┌──────────────────────────┐
 │                    │ ◄──────────────────────  │  Megha — Findora Memory  │
 └─────────┬──────────┘                          │  :8001  /memory/*        │
           │ login, uploads                      │  SQLite/PostgreSQL + NLQ │
 ┌─────────▼──────────┐   include_router(...)    └──────────────────────────┘
 │  Kavya             │ ── can mount BOTH services inside the main FastAPI app
 │  FastAPI backend   │
 └────────────────────┘
```

## The contract: `DetectionEvent`

Both packages contain the same `contracts.py`. Vision sends it, Memory stores it.
`label` is a registered personal item (`car_key`) when Vision recognised one, otherwise the
category (`keys`); `category` always holds the category.

```json
{
  "event_id": "4b1c...",            "event_type": "put_down",
  "label": "car_key",               "display_name": "Car key",      "category": "keys",
  "confidence": 0.82,               "bbox": [412, 300, 470, 352],
  "frame_width": 1280,              "frame_height": 720,
  "track_id": 7,                    "near_hand": false,
  "camera_id": "cam-1",             "camera_name": "Living Room",
  "location": {"anchor": "key hook", "relation": "on", "region": "top left", "description": "on the key hook"},
  "timestamp": "2026-11-20T14:31:05Z",
  "user_id": "default",
  "snapshot_jpeg_b64": "/9j/4AAQ...", "crop_jpeg_b64": "/9j/4AAQ..."
}
```

## Option A — run them as two services (simplest, recommended for the demo)

```bash
# terminal 1 (Megha)
cd findora-memory   &&  python -m findora_memory serve --seed-demo     # http://localhost:8001
# terminal 2 (Kavana)
cd findora-vision   &&  python -m findora_vision serve                  # http://localhost:8002
```

Vision automatically POSTs every event to `http://127.0.0.1:8001/memory/events`
(retries if Memory is restarting, and also keeps `data/events.jsonl` as a backup).

## Option B — mount both inside Kavya's FastAPI app

```bash
pip install -e ../findora-memory -e ../findora-vision
```

```python
from fastapi import FastAPI
from findora_memory.api import create_memory_router
from findora_memory.contracts import DetectionEvent as MemoryEvent
from findora_memory.service import MemoryService
from findora_vision.api import VisionService, create_vision_router
from findora_vision.config import VisionConfig
from findora_vision.sinks import CallbackSink, MultiSink

app = FastAPI()
memory = MemoryService()                                   # FINDORA_* env vars / .env
cfg = VisionConfig.load()
vision = VisionService(cfg, sink=MultiSink([CallbackSink(lambda ev: memory.ingest(MemoryEvent.model_validate(ev.model_dump())))]))

app.include_router(create_memory_router(memory))   # /memory/*
app.include_router(create_vision_router(vision))   # /vision/*
```

A runnable copy is in `findora-vision/examples/combined_app.py`.

## Frontend (Vinutha) — the calls you need

| Screen | Call |
|---|---|
| Camera page (live) | WebSocket `ws://HOST:8002/vision/ws?camera_name=Living%20Room` — send JPEG frames as binary, receive `{items, hands, events, ...}` and draw `items[].bbox` |
| Upload a photo | `POST /vision/detect` (multipart `file`, `emit_events=true`) → `items[]`, `annotated_jpeg_b64` |
| Detected objects | `items[]` from either call above (`label`, `display`, `confidence`, `bbox`, `status`) |
| Object history page | `GET /memory/sightings?label=keys&limit=50` |
| Search keys / wallet | `GET /memory/search?q=keys` or `POST /memory/ask {"question": "Where are my keys?"}` |
| Last image + time | `GET /memory/items/keys/last-seen` → `snapshot_url`, `when_text`, `where_text` |
| Item cards | `GET /memory/items` |

Logged-in user: send header `X-User-Id: <user id>` to Memory, and `user_id` to Vision —
every memory is stored per user.

Full endpoint lists: `findora-vision/API.md` and `findora-memory/API.md`,
or the interactive docs at `/docs` on each server.
