# Findora Vision — AI/ML module of FindoraAI

**Owner: Kavana (AI/ML — object detection & hand interaction)**

Findora Vision watches a camera (laptop webcam, a phone over Wi-Fi, or a video),
finds personal items **in your hand**, follows them, and records the moment you
**put them down** — with *where* ("on the table in the Living Room") and a
privacy-safe photo. Those memories go to **Findora Memory** (Megha's module),
which answers "Where did I leave my keys?".

## What it does (and how it goes beyond the original task list)

| Task in the plan | What this module does |
|---|---|
| Set up YOLO and OpenCV | **YOLOE-26 (2026, open-vocabulary YOLO)** — finds *keys* and *wallets* even though normal YOLO models have no such classes. Runs on **ONNX Runtime** — no PyTorch needed, starts in seconds. **Prompt ensembling**: each class is described by several phrases ("keys", "a bunch of keys", "car key", …) averaged in CLIP space for robustness. |
| Access mobile camera video | Phone **browser** (no app — WebSocket streaming, HTTPS mode included), **IP Webcam / DroidCam** apps, RTSP, laptop webcam, video files. Auto-reconnect, always processes the newest frame (no lag build-up). |
| Detect keys and wallets | keys, wallet, phone, glasses, TV remote, earbuds, watch, bag — vocabulary is one YAML file. Uses the **Large** model when the laptop can run it live (GPU / Apple Neural Engine / fast CPU), otherwise the **Medium** model — chosen automatically. Photos always use Large. |
| Detect objects only near the hand | **Google MediaPipe** hand landmarks (21 points, fingertips) + the detector's own hand class as backup. **Hand-zoom pass**: the area around each hand is re-analysed at high resolution, so small items like keys are detected far more reliably. |
| Display bounding boxes | Polished overlay: corner-bracket boxes, labels with confidence & track ID, IN HAND / PLACED chips, hand skeleton, furniture outlines, HUD, event toasts. Same look in the desktop window, the MJPEG stream and the web console. |
| *(extra)* **Which keys?** | **My Items — personal item recognition.** The detector only knows "keys"; register *your* items once ("Car key", "House key", "Bike key", "Dad's wallet") from 1–5 photos or a few seconds in front of the camera, and a second AI model — **Meta DINOv2** item fingerprints (+ colour) — recognises *which* one it is. Memories and answers then use the real name. Unsure matches stay generic ("keys") instead of guessing. |
| *(extra)* **Where exactly?** | **Named zones** — draw "key hook", "shoe rack", "TV unit" once on the camera image; answers become "on the key hook". **Low-light boost** for dark rooms. |
| *(extra)* | **Tracking** (ByteTrack-style, stable IDs), **interaction engine** (picked up → put down → carried away, handles keys hidden inside a fist), **location reasoning** ("on the table", "near the sofa"), **privacy** (faces blurred before anything is stored), **REST + WebSocket API**, **live web console**, offline video processing, 31 automated tests. |

## Quick start (VS Code, Windows / macOS / Linux)

Requirements: **Python 3.11 or 3.12** (3.10–3.13 work) — https://www.python.org/downloads/
(Windows: tick *"Add python.exe to PATH"* in the installer.)

1. Unzip, then in VS Code: **File → Open Folder… → `findora-vision`**.
2. Open a terminal (**Terminal → New Terminal**) and run the setup script once:
   - Windows: `setup.bat`
   - macOS / Linux: `bash setup.sh`

   It creates `.venv`, installs everything and runs a self-check. (Manual alternative below.)
3. VS Code: press **Ctrl+Shift+P → "Python: Select Interpreter" → `.venv`**.
4. Run it — either the **Run and Debug** panel (▶ "Live camera (webcam)") or a terminal:

```bash
python -m findora_vision live                 # laptop webcam, window with live overlay
python -m findora_vision serve                # web console at http://localhost:8002 (+ API)
```

Start **Findora Memory** too (Megha's zip, `python -m findora_memory serve`) so the
memories are stored and searchable. Without it, events are still saved locally in
`data/events.jsonl` and sent automatically as soon as Memory is running.

<details><summary>Manual setup (without the script)</summary>

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python -m findora_vision doctor
```
</details>

## Using a phone as the camera

| Option | How |
|---|---|
| **Phone browser (no app)** | `python -m findora_vision serve --https`, open the printed `https://<laptop-ip>:8002` on the phone (same Wi-Fi), accept the one-time certificate warning, press **Start camera**. Choose *Back* lens. |
| **Android — IP Webcam app** | Start the app's server, then `python -m findora_vision live --source http://<phone-ip>:8080/video` |
| **Android / iPhone — DroidCam** | `python -m findora_vision live --source http://<phone-ip>:4747/video` |
| **iPhone + Mac** | Continuity Camera appears as a webcam: `--source 1` |

Name the room so answers say *where*: `--room "Bedroom"`.

## Commands

| Command | What it does |
|---|---|
| `python -m findora_vision live [--source S] [--room R] [--all-items] [--wearable] [--cpu] [--record out.mp4]` | Live window. Keys: **Q** quit · **H** hand-focus on/off · **W** wearable on/off · **D** show model scores · **A** furniture boxes · **S** screenshot · **Space** pause |
| `python -m findora_vision serve [--source S] [--https] [--port 8002]` | API + web console (`/`), API docs at `/docs`. With `--source` the server camera is also streamed (MJPEG). |
| `python -m findora_vision detect samples/*.jpg [--send]` | Analyse photos → annotated copies in `data/output/` |
| `python -m findora_vision video clip.mp4 [--send]` | Process a video → annotated MP4 + events JSON |
| `python -m findora_vision doctor [--camera]` | Checks Python, packages, models, hardware acceleration, memory server |
| `python -m findora_vision bench` | Model speed on this computer |
| `python -m findora_vision build-model --size l` | *(optional)* change the vocabulary — needs `requirements-train.txt` |
| `python -m findora_vision train --data data.yaml` | *(optional)* fine-tune on your own photos — see below |

| `python -m findora_vision enroll --name "Car key" --category keys --camera` | register a personal item live (hold it in front of the camera, turn it slowly) |
| `python -m findora_vision enroll --name "House key" --category keys photo1.jpg photo2.jpg` | register from photos |
| `python -m findora_vision items [--remove car_key]` | list / remove registered items |
| `python -m findora_vision zones` | draw named places (key hook, shoe rack…) on the camera image |

`--all-items` switches from *hand-focus* (only items a hand touched — the project
requirement) to *full scene* (remember every item in view).

## Wearable first-person camera (camera clipped on the shirt)

```bash
python -m findora_vision live --wearable --source http://<camera-ip>/stream     # or the Wearable toggle in the web console
```

In wearable mode only **your own hands** count: in a chest-camera view they enter from the bottom
of the frame and are large. Hands of other people (higher up, smaller) and anything they hold are
ignored; faces are never recorded (only blurred). Any camera that streams over Wi-Fi works as the
source: an ESP32-CAM / Raspberry Pi camera (MJPEG `http://...`), an action camera in webcam mode
(`--source 1`) or RTMP/RTSP stream, or a phone (web console over `serve --https`).

## If something is not detected

1. Press **D** in the live window (or start with `--debug-scores`): grey boxes show every item the
   model considered with its score, even below the threshold — you can see *why* it was skipped.
2. Try `--cpu` (rules out a graphics-driver problem on some Windows laptops).
3. Check the photo path: `python -m findora_vision detect my_photo.jpg` (uses the Large model).
4. Lower a class threshold in `config/vision.yaml`, e.g. `class_conf: {wallet: 0.18, keys: 0.15}`.

On slower laptops live video runs the Medium model for speed, and the **Large model re-checks the
area around your hands** automatically (more often on fast computers, every few seconds on slow ones).

## Telling your own items apart (car key vs house key vs bike key)

1. Register each item once — any of:
   * web console → **My items** panel → name + category → *Choose photos* or *Capture 5 views from the live camera*
   * `python -m findora_vision enroll --name "Car key" --category keys --camera`
   * `python -m findora_vision enroll --name "Bike key" --category keys bike1.jpg bike2.jpg`
2. That's it. When a `keys` detection looks like one of your registered keys, the overlay, the
   event and the memory use its name ("Car key put down on the key hook"). In Findora Memory you
   can ask *"where is my car key?"* or *"where are my keys?"* (answers for each registered key).

How it decides: the item is cropped, turned into a DINOv2 fingerprint (a 384-number "visual
signature") plus a colour histogram, and compared with the registered views of items **in the
same category**. It must pass a similarity threshold (0.66) **and** beat the second-best item by a
margin (0.04), and a tracked item's identity is decided by voting over several frames, so one
blurry frame can't relabel it. Calibrated on real photos: the same wallet photographed twice scored
0.70 overall, different wallets ≤ 0.60. Tips: register 3–5 views from different sides, in your own
room's light; add more views any time (web console or `POST /vision/items/{id}/views`).

## How it works

```
camera frame
  → YOLOE-26 (ONNX)          items + hands + faces + furniture in one pass
  → MediaPipe hands           21 landmarks per hand (merged with detector hands)
  → hand-zoom pass            re-detect inside each hand region at high resolution
  → tracker                   same object = same ID across frames
  → My Items                  DINOv2 fingerprint → "Car key" / "House key" (voting over frames)
  → interaction engine        near-hand test (fingertips/overlap) → picked_up, put_down,
                              carried_away, seen   (occlusion-aware)
  → location                  named zone ("on the key hook") › furniture ("on the table") › position in view
  → privacy filter            faces blurred in every stored image
  → DetectionEvent ─────────► Findora Memory (HTTP, retries)  +  data/events.jsonl
```

Code map: `detector.py` (ONNX inference, decoding, NMS) · `hands.py` · `tracker.py` ·
`interaction.py` · `reid.py` (personal items) · `enroll.py` (registration, zones) · `location.py` · `privacy.py` · `pipeline.py` (glues it together) ·
`draw.py` (overlay) · `api.py` (REST/WebSocket/MJPEG) · `live.py` (desktop & video) ·
`sinks.py` (sending events) · `sources.py` (cameras) · `contracts.py` (shared with Memory).

## Speed and hardware

| Computer | What happens |
|---|---|
| Windows with any GPU (Intel Iris/UHD, AMD, NVIDIA) | `onnxruntime-directml` is installed automatically → GPU acceleration |
| Mac (Apple Silicon) | CoreML / Neural Engine automatically (first start compiles the model ~10 s, cached after) |
| CPU only | Medium model is selected automatically for smooth live video; add `--no-zoom` if still slow |

Measured on an Apple M-series laptop: Large model 100–150 ms per frame (≈5–6 fps with hands + zoom), Medium ≈85 ms.

## Accuracy notes

* Keys are small, thin and shiny — keep them within ~1.5 m of the camera; good light helps a lot.
* The hand-zoom pass is what makes keys-in-hand reliable — keep it on if your laptop allows.
* Known limit: on some photos keys lying in an open palm can be read as *glasses*. Fine-tuning fixes this.
* Personal items must look different enough to tell apart (a car fob vs a brass house key is easy;
  two identical silver keys are not — put them on different keyrings or register the keyring).
* Dark rooms: the low-light boost helps, but a lamp helps more.
* For the best possible accuracy on **your own** keys and wallet, fine-tune (≈200 labelled photos, Roboflow/CVAT export in YOLO format):
  ```bash
  pip install -r requirements-train.txt
  python -m findora_vision train --data path/to/data.yaml --size s --epochs 60
  python -m findora_vision live --model models/findora-custom.onnx
  ```

## Configuration

Everything is in `config/vision.yaml` (camera, model, thresholds, hand-zoom, interaction timings,
privacy, memory URL). The vocabulary (what to detect) is `config/vocabulary.yaml`.

## Tests

```bash
python -m pytest            # 41 tests: decoding, tracking, interactions, personal items (real photos), zones, low light, location, sinks, API, WebSocket
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open video source 0` | Close Zoom/Teams/other apps using the camera, or try `--source 1` |
| Phone browser says camera not allowed | Use `serve --https` and open the **https://** address |
| `memory server not reachable` | Start Findora Memory; events wait in `data/events.jsonl` and are retried |
| Slow / low FPS | `python -m findora_vision bench`; use `--no-zoom`, or set `model.path: models/findora-yoloe26m.onnx` |
| MediaPipe not installed | Works anyway (uses the detector's hand class); `pip install mediapipe` for landmarks |

## Credits & licences

YOLOE-26 by Ultralytics (AGPL-3.0) — the ONNX files in `models/` are exported from it.
MediaPipe Hand Landmarker by Google (Apache-2.0). DINOv2 by Meta AI (Apache-2.0) — `models/item_embedder.onnx`. Sample photos: see `samples/ATTRIBUTION.md`.
