# Findora Vision — API reference

Base URL: `http://localhost:8002` (interactive docs: `/docs`). All routes are under `/vision`.

## `GET /vision/health`
`{"status": "ok", "service": "findora-vision", "version": "1.0.0", "model": "findora-yoloe26l.onnx", "uptime_s": 12.3}`

## `GET /vision/info`
Model, vocabulary (`detector.classes[]` with label, kind, threshold), hand backend, memory sink status.

## `POST /vision/detect` — analyse one photo
Multipart form:

| field | type | default | meaning |
|---|---|---|---|
| `file` | image (JPEG/PNG) | required | the photo |
| `camera_name` | text | config | room name used in memories |
| `camera_id` | text | config | |
| `user_id` | text | `default` | logged-in user |
| `annotate` | bool | `true` | return `annotated_jpeg_b64` |
| `emit_events` | bool | `false` | also store the found items in Findora Memory |
| `hand_only` | bool | `false` | only report items that are in a hand |
| `include_images` | bool | `false` | include snapshots in `events[]` |

Response:
```json
{
  "width": 1280, "height": 720, "inference_ms": 140.2, "zoom_passes": 1,
  "items": [{"track_id": null, "label": "wallet", "display": "Wallet", "bbox": [171, 17, 865, 518],
             "confidence": 0.83, "status": "in_hand", "near_hand": true, "visible": true, "relevant": true}],
  "hands": [{"bbox": [...], "score": 0.97, "handedness": "Right", "source": "mediapipe", "landmarks": [[x, y], ...21]}],
  "anchors": [{"label": "table", "display": "table", "confidence": 0.6, "bbox": [...]}],
  "faces": [], "events": [...], "annotated_jpeg_b64": "/9j/..."
}
```

JavaScript (Vinutha):
```js
const form = new FormData();
form.append("file", fileInput.files[0]);
form.append("camera_name", "Living Room");
form.append("emit_events", "true");
const res = await fetch("http://localhost:8002/vision/detect", { method: "POST", body: form });
const data = await res.json();
img.src = "data:image/jpeg;base64," + data.annotated_jpeg_b64;   // photo with boxes drawn
```

Each item: `label` (personal item id if recognised, else the category), `category` (`keys`, `wallet`…),
`instance_id` (e.g. `car_key` or `null`), `display` ("Car key" / "Keys"), `match_score`.
Results also contain `zones` (named places, pixel boxes) and `low_light` (true when the boost was applied).

## My Items — personal item registration

| Method & path | |
|---|---|
| `GET /vision/items` | `{"enabled": true, "categories": ["keys", "wallet", ...], "items": [{"id": "car_key", "name": "Car key", "category": "keys", "views": 5}]}` |
| `POST /vision/items` | multipart: `name`, `category`, `files` (1–12 photos) → `201 {"item": {...}, "accepted": [...], "rejected": [{"file", "reason"}]}`; 422 if no photo shows the item |
| `POST /vision/items/{id}/views` | multipart `files` — add more views |
| `DELETE /vision/items/{id}` | remove |
| `GET /vision/items/{id}/photo` | thumbnail JPEG |

```js
const fd = new FormData(); fd.append("name", "Car key"); fd.append("category", "keys");
for (const f of fileInput.files) fd.append("files", f);
await fetch("http://localhost:8002/vision/items", { method: "POST", body: fd });
```

## `WS /vision/ws` — live camera stream
Query: `camera_name`, `camera_id`, `user_id`, `hand_only` (bool), `annotate` (bool, server draws the overlay).

Client → server:
* **binary message**: one JPEG frame (send the next frame after you receive the result)
* text `{"type": "config", "hand_only": true, "camera_name": "Kitchen"}` → `{"type": "config_ok", ...}`
* text `{"type": "reset"}` — forget tracking state
* text `{"type": "frame", "image": "data:image/jpeg;base64,..."}` — alternative to binary

Server → client: `{"type": "result", "items": [...], "hands": [...], "anchors": [...], "events": [...], "fps": 5.1, "inference_ms": 120}`
(`events[]` include a small `crop_jpeg_b64`), or `{"type": "error", "message": "..."}`.

```js
const ws = new WebSocket("ws://localhost:8002/vision/ws?camera_name=Living%20Room&hand_only=true");
ws.binaryType = "arraybuffer";
ws.onmessage = (m) => { const r = JSON.parse(m.data); if (r.type === "result") { draw(r.items); sendNextFrame(); } };
function sendNextFrame() { canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((b) => b.arrayBuffer().then((buf) => ws.send(buf)), "image/jpeg", 0.8); }
ws.onopen = sendNextFrame;
```
`bbox` values are in the pixel space of the frame you sent — scale them to your `<video>` size.

## `GET /vision/stream.mjpg`
Annotated live video of the server-side camera (start with `serve --source 0`). Use as `<img src="...">`.

## `GET /vision/camera/state`
Latest result of the server-side camera (same shape as a WebSocket result).

## `GET /vision/events/recent?limit=20&with_images=true`
Most recent events (with small crops) — for a live feed.

## Event types
| `event_type` | meaning |
|---|---|
| `picked_up` | an item has been in a hand for a few frames |
| `put_down` | the item left the hand and is resting — **the key memory** |
| `carried_away` | the item left the camera view in a hand |
| `seen` | item seen (single photos, full-scene mode, periodic heartbeat) |
