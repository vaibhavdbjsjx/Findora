# Findora Memory — API reference

Base URL `http://localhost:8001` · interactive docs `/docs` · all routes under `/memory`.
**User**: header `X-User-Id: <id>` (or `?user_id=`), default `default`.
**API key** (only if `FINDORA_API_KEY` is set): header `X-API-Key` on POST/DELETE routes.

## Store memories
| Method & path | Body | Result |
|---|---|---|
| `POST /memory/events` | `DetectionEvent` JSON (see `INTEGRATION.md`) | `201 {"status": "created" \| "merged" \| "duplicate", "sighting_id": 12, "label": "keys"}` |
| `POST /memory/events/batch` | `[DetectionEvent, ...]` (max 200) | `{"results": [...]}` |
| `POST /memory/events/upload` | multipart: `event` (JSON text), `snapshot` (file), `crop` (file) | same as above |

Invalid images / fields → `422`.

## Read
| Method & path | Notes |
|---|---|
| `GET /memory/items` | every item with `last_sighting` and `assessment` (`likely_there` / `in_hand` / `carried_away` + text + confidence) |
| `GET /memory/items/{label}` | item + `history` (latest 20) |
| `GET /memory/items/{label}/last-seen` | **last detected image and time**: `snapshot_url`, `crop_url`, `thumb_url`, `bbox`, `when_text`, `ago_text`, `where_text`, `assessment` (404 if never seen) |
| `GET /memory/items/{label}/history?start&end&camera&limit&offset` | paged history |
| `GET /memory/sightings?label&camera&event_type&start&end&limit&offset` | timeline (all items) |
| `GET /memory/sightings/{id}` | one memory |
| `GET /memory/search?q=keys` | items + places matching the text (typo tolerant) |
| `POST /memory/ask` `{"question": "Where did I leave my keys?"}` | natural-language answer |
| `GET /memory/ask?q=...` | same, as GET |
| `GET /memory/cameras` | rooms / cameras with counts |
| `GET /memory/stats` | totals, today, storage saved by merging, media size |
| `GET /memory/media/{path}` | JPEG (decrypted if encryption is on) |
| `GET /memory/export.csv` · `GET /memory/export.json` | export |
| `GET /memory/health` | liveness |

A sighting looks like:
```json
{
  "id": 14, "label": "car_key", "category": "keys", "display_name": "Car key", "icon": "🔑",
  "event_type": "put_down", "event_text": "put down",
  "first_seen": "2026-11-20T14:35:02Z", "last_seen": "2026-11-20T14:37:10Z", "observations": 3,
  "confidence": 0.82, "camera_id": "cam-living", "camera_name": "Living Room",
  "location": {"anchor": "table", "relation": "on", "region": "middle right", "description": "on the table"},
  "where_text": "on the table in the Living Room",
  "bbox": [756, 314, 904, 571], "frame_width": 960, "frame_height": 640, "near_hand": false,
  "snapshot_url": "/memory/media/2026/11/20/..._snapshot.jpg", "crop_url": "...", "thumb_url": "...",
  "when_text": "today at 2:37 PM", "ago_text": "38 minutes ago"
}
```

An answer looks like:
```json
{
  "question": "Where did I leave my keys?", "intent": "where", "items": ["keys"],
  "answer": "You put your keys down on the table in the Living Room today at 2:35 PM (38 minutes ago). ...",
  "evidence": [ <sighting + "assessment"> ], "confidence": 0.95,
  "suggestions": ["Where did I leave my wallet?", ...],
  "parsed": {"intent": "where", "labels": ["keys"], "time": null, "place": null, "anchor": null, "event_types": null}
}
```

## Privacy & maintenance
| Method & path | |
|---|---|
| `DELETE /memory/sightings/{id}` | delete one memory and its photos |
| `DELETE /memory/items/{label}` | forget an item completely |
| `POST /memory/maintenance/cleanup?retention_days=30&keep_min=5` | delete old photos (text memories kept), remove orphan files |

## JavaScript examples (Vinutha)
```js
const API = "http://localhost:8001/memory";
const headers = { "X-User-Id": currentUser.id };

// history page
const { results } = await (await fetch(`${API}/sightings?label=keys&limit=50`, { headers })).json();

// last image + time
const last = await (await fetch(`${API}/items/wallet/last-seen`, { headers })).json();
img.src = "http://localhost:8001" + last.snapshot_url;  caption.textContent = `${last.where_text} · ${last.ago_text}`;

// search box
const ans = await (await fetch(`${API}/ask`, { method: "POST", headers: { ...headers, "Content-Type": "application/json" },
  body: JSON.stringify({ question: input.value }) })).json();
answerText.textContent = ans.answer;
```
