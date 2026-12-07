# FindoraAI – Backend (Kavya)

FastAPI + PostgreSQL. This is the **single backend for the whole app** — it mounts:

| Prefix | What |
|---|---|
| `/auth/login` | login (`{username, password}`; first login creates the account, stored in the `users` table) |
| `/vision/*` | Findora Vision (`../findora-vision`) — live WebSocket `/vision/ws`, photo `/vision/detect` |
| `/memory/*` | Findora Memory (`../findora-memory`) — items, sightings, `/memory/ask`; stored in the same PostgreSQL DB |
| `/upload`, `/detect`, `/history`, `/search` | original Object Finder routes (`detected_objects` table) |

Every event from Vision goes straight into Memory and is also copied into `detected_objects`.

**Quick start:** in the project root run `npm run dev` (or double-click `start-findora.bat`) — backend :8000 and
React app :5173 start together in one terminal via `concurrently`; Ctrl+C stops both.
First-time setup on a new PC: `npm run setup` in the project root, then copy `.env.example` → `.env` in
`findora-backend` and `findora-frontend` and fill in your PostgreSQL password.

**Settings** live in `findora-backend/.env` (`DATABASE_URL`, `HOST`, `PORT`, `FINDORA_*` memory options) and
`findora-frontend/.env` (`FINDORA_BACKEND_URL`, `FRONTEND_PORT`).

The React app (`../findora-frontend`) reaches this server through the Vite proxy, so on a phone just open
`http://<laptop-ip>:5173` (live camera in a phone browser needs HTTPS; photo upload works over HTTP).

## 1. Install PostgreSQL
**Windows/Mac:** download from https://www.postgresql.org/download/ and install.
During install, set a password for the `postgres` user (e.g. `postgres`) and keep port `5432`.
pgAdmin is installed with it.

**Or with Docker:**
```bash
docker run --name object-db -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=object_finder -p 5432:5432 -d postgres:16
```
(With Docker the database is already created, so skip step 2.)

## 2. Create the database
Open **SQL Shell (psql)** or pgAdmin's Query Tool and run:
```sql
CREATE DATABASE object_finder;
```
The table is created automatically when the backend starts. `schema.sql` has the same table if you want to create it by hand.

## 3. Set up Python
```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Use Python 3.10 or 3.11 (mediapipe may not install on newer versions).

## 4. Connect to the database
Default connection (in `database.py`):
```
postgresql+psycopg2://postgres:postgres@localhost:5432/object_finder
```
If your password is different, either edit that line or set an environment variable:
```bash
# Windows (cmd)
set DATABASE_URL=postgresql+psycopg2://postgres:YOURPASSWORD@localhost:5432/object_finder
# Mac/Linux
export DATABASE_URL=postgresql+psycopg2://postgres:YOURPASSWORD@localhost:5432/object_finder
```
If the password has special characters like `@` or `#`, URL-encode them (`@` → `%40`, `#` → `%23`).

## 5. Model
Put Kavana's trained `best.pt` in this folder.
Without it, the backend uses `yolov8n.pt` and detects **cell phone** so you can test the full flow.

## 6. Run
```bash
venv\Scripts\python -m uvicorn main:app --host 0.0.0.0 --port 8000
```
(Startup takes ~30–60 s while the Vision models load. Avoid `--reload`: it reloads the models on every edit.)
Test page: http://localhost:8000/docs
From a phone on the same Wi-Fi: http://<laptop-ip>:8000 (find the IP with `ipconfig`).

Check the data in psql/pgAdmin:
```sql
SELECT * FROM detected_objects ORDER BY timestamp DESC;
```

## 7. API contract (share with the team)

| Method | URL | Send | Returns |
|---|---|---|---|
| GET | `/` | – | `{status: "ok"}` |
| POST | `/detect` | form-data `image` (camera frame) | `{width, height, detections:[{name, conf, box:[x1,y1,x2,y2]}]}` and saves new detections |
| POST | `/upload` | form-data `object_name`, `image`, optional `confidence` | saved record |
| GET | `/history` | optional `?object_name=keys&limit=50` | list, newest first |
| GET | `/search/{name}` | e.g. `/search/keys` | `{object_name, image_url, last_seen, confidence}` or 404 |
| DELETE | `/history/{id}` | – | `{deleted: id}` |

Images: `http://<laptop-ip>:8000` + `image_url`. Image files are kept in `uploads/`; PostgreSQL stores the path.
The same object is saved at most once every 30 seconds (`DUPLICATE_WINDOW_SECONDS` in main.py).

## 8. How others connect
**Vinutha (React):**
```js
const API = "http://192.168.1.5:8000";
fetch(`${API}/history`).then(r => r.json());
fetch(`${API}/search/keys`);
const fd = new FormData(); fd.append("image", blob, "frame.jpg");
fetch(`${API}/detect`, { method: "POST", body: fd });
```
**Kavana (Python script, optional):**
```python
import requests, cv2
_, buf = cv2.imencode(".jpg", frame)
requests.post("http://localhost:8000/upload",
              data={"object_name": "keys", "confidence": 0.82},
              files={"image": ("frame.jpg", buf.tobytes(), "image/jpeg")})
```
**Megha (database):** connect to the same `object_finder` database in pgAdmin to check records and test search/history.

## Troubleshooting
- `password authentication failed` → wrong password in `DATABASE_URL`.
- `database "object_finder" does not exist` → run step 2.
- `connection refused` → PostgreSQL service isn't running (Windows: Services → postgresql → Start).

## Files
- `database.py` – PostgreSQL connection
- `models.py` – `detected_objects` table
- `schema.sql` – same table in plain SQL (optional)
- `main.py` – all API routes
- `detector.py` – YOLO + hand check used by `/detect`
- `uploads/` – saved images (created automatically)
