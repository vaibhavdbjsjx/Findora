# Findora Memory — Database & Object Memory module of FindoraAI

**Owner: Megha (Database, object memory, search & system testing)**

Findora Memory is the long-term memory of FindoraAI. It stores every moment the
vision engine reports (an item **picked up**, **put down**, **carried away** or
**seen**) with time, room, furniture and a privacy-safe photo, and answers
questions in plain English:

> **"Where did I leave my keys?"**
> *You put your keys down on the table in the Living Room today at 2:35 PM (38 minutes ago). I haven't seen them move since, so they're most likely still there.* + the photo, with the keys boxed.

## What it does (and how it goes beyond the original task list)

| Task in the plan | What this module does |
|---|---|
| Store detected object details | SQL database (SQLite by default, **PostgreSQL/MySQL** by changing one URL): items, cameras/rooms, sightings, idempotent event log. Photos validated, re-encoded (camera/GPS metadata stripped), thumbnailed; **optional AES encryption at rest**. |
| Maintain detection history | Full timeline per item, per room, per event type, with paging and filters. **Smart merging**: repeated sightings at the same place become one record (first seen → last seen, ×N), which keeps the database small (project objective: less storage). |
| Search for keys and wallets | Keyword search **and natural-language questions** — offline, no paid AI: where / when / did I take it / what's on the table / how many times / history / what did I put down last. Typo-tolerant ("wallat" → wallet) and understands time ("yesterday evening", "in the last 2 hours", "since 5pm", "on Monday"). |
| Display last detected image and time | `GET /memory/items/{item}/last-seen` → photo URL, box, "today at 2:35 PM", "38 minutes ago", where. Plus a polished **dashboard** with an ask bar (voice input too), photo evidence with the box drawn, item cards and a timeline. |
| Test the complete system | **84 automated tests**, a one-command **test report** (`TEST_REPORT.md` for the project report) and a **live system test** that drives Vision + Memory together. |
| *(extra)* **Which keys?** | **Personal items**: memories arrive as "Car key", "House key", "Dad's wallet" (recognised by Findora Vision's My Items). Each has a **category** — *"where is my car key?"* answers for that key, *"where are my keys?"* answers for every key. Unregistered items still work as "keys". |
| *(extra)* **Named places** | Zones drawn on the camera ("key hook", "shoe rack") are understood in questions: *"what's on the key hook?"* |
| *(extra)* | "Where is it probably now?" reasoning (put down → likely still there; carried away → probably with you), per-user data (`X-User-Id`), retention policy & orphan clean-up, delete / forget item (privacy), CSV/JSON export, API key for writes, demo data built from real model detections. |

## Quick start (VS Code, Windows / macOS / Linux)

Requirements: **Python 3.11 or 3.12** (3.10–3.13 work).

1. Unzip, VS Code → **File → Open Folder… → `findora-memory`**.
2. Terminal → run once: `setup.bat` (Windows) or `bash setup.sh` (macOS/Linux).
3. **Ctrl+Shift+P → "Python: Select Interpreter" → `.venv`**.
4. Start it (Run and Debug ▶ "Memory server + demo data", or):

```bash
python -m findora_memory serve --seed-demo      # dashboard: http://localhost:8001   API docs: /docs
```

`--seed-demo` loads 3 days of realistic memories (real photos + real detections) the first time,
so the dashboard and the frontend can be built before the camera is connected.

<details><summary>Manual setup</summary>

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements-dev.txt
python -m findora_memory serve --seed-demo
```
</details>

## Commands

| Command | |
|---|---|
| `python -m findora_memory serve [--seed-demo] [--port 8001]` | API + dashboard |
| `python -m findora_memory ask "where are my keys?"` | ask from the terminal |
| `python -m findora_memory seed [--reset]` | load demo data |
| `python -m findora_memory stats` | database statistics |
| `python -m findora_memory cleanup [--days 30] [--keep 5]` | photo retention policy |
| `python -m findora_memory export --format csv --out memories.csv` | export |
| `python -m findora_memory test-report` | run all tests → `TEST_REPORT.md` |
| `python scripts/system_test.py` | **end-to-end test of the whole system** (Vision + Memory running) → `SYSTEM_TEST_REPORT.md` |

## Questions it understands

| Ask | Answer type |
|---|---|
| Where did I leave my keys? · wheres my wallat · have you seen my AirPods | last place + time + photo + "probably still there / with you" |
| When did I last put my wallet down? · what time did I pick up my phone | time of that moment |
| Did I take my wallet with me? · do I have my keys | yes / probably / probably not, with reason |
| Where is my car key? · did I take dad's wallet? | your registered personal items by name |
| Where are my keys? | every registered key (car key, house key…) one by one |
| What's on the table? · what's on the key hook? · what did you see in the kitchen | items currently there |
| How many times did I pick up my keys today? | count |
| Show me everywhere my keys have been this week | timeline |
| What did I put down last? | most recent activity |
| What items do you track? · summary · help | overview |

Time phrases: today, yesterday, this morning/afternoon/evening, last night, yesterday evening,
in the last N minutes/hours/days, N hours ago, since/after/before 5pm, on Monday, this week, last week.

## Database

```
items            (user_id, label, display_name, category, icon, last_seen_at, sightings_count)
cameras          (user_id, camera_id, name, last_event_at)
sightings        (item, camera, event_type, first_seen, last_seen, observations, confidence, bbox,
                  anchor, relation, region, location_text, snapshot/crop/thumb paths, near_hand, track_id)
ingested_events  (event_id → sighting)   # retries never create duplicates
```

Older databases are upgraded automatically on start (new columns are added, no data is lost).

Settings (environment variables or a `.env` file — copy `.env.example`):
`FINDORA_DB_URL` (e.g. `postgresql+psycopg://user:pass@localhost/findora`), `FINDORA_MEDIA_DIR`,
`FINDORA_ENCRYPT_MEDIA=true`, `FINDORA_API_KEY`, `FINDORA_MERGE_WINDOW_S`, `FINDORA_RETENTION_DAYS`,
`FINDORA_KEEP_MIN_PER_ITEM`, `FINDORA_TIMEZONE` (e.g. `Asia/Kolkata`), `FINDORA_PORT`.

## API (summary — full list in `API.md`, interactive at `/docs`)

`POST /memory/events` · `POST /memory/events/batch` · `POST /memory/events/upload` (multipart) ·
`GET /memory/items` · `GET /memory/items/{item}` · `GET /memory/items/{item}/last-seen` ·
`GET /memory/items/{item}/history` · `DELETE /memory/items/{item}` · `GET /memory/sightings` ·
`GET|DELETE /memory/sightings/{id}` · `GET /memory/search?q=` · `POST /memory/ask` · `GET /memory/ask?q=` ·
`GET /memory/cameras` · `GET /memory/stats` · `GET /memory/media/{path}` · `POST /memory/maintenance/cleanup` ·
`GET /memory/export.csv` · `GET /memory/export.json` · `GET /memory/health`

Mount inside Kavya's backend: see `INTEGRATION.md`.

## Testing the complete system

```bash
python -m pytest                       # 84 unit + API + end-to-end tests (no camera needed)
python -m findora_memory test-report   # same, written as a table to TEST_REPORT.md
# with both servers running (memory :8001, vision :8002):
python scripts/system_test.py          # drives the real Vision model + Memory → SYSTEM_TEST_REPORT.md
```

## Code map

`service.py` (storage rules, queries, reasoning) · `nlq.py` (question understanding) ·
`answers.py` (answer wording) · `api.py` (REST) · `models.py` / `db.py` (database) ·
`media.py` (photos, encryption) · `seed.py` (demo data) · `static/index.html` (dashboard) ·
`contracts.py` (shared with Vision).

## Troubleshooting

| Problem | Fix |
|---|---|
| Port 8001 in use | `python -m findora_memory serve --port 8011` (and set the same URL in Vision's `config/vision.yaml`) |
| Empty dashboard | `python -m findora_memory seed` or start Findora Vision |
| Wrong times | set `FINDORA_TIMEZONE=Asia/Kolkata` in `.env` |
| Start fresh | stop the server and delete the `data/` folder |

Demo photos: see `findora_memory/demo/ATTRIBUTION.md`.
