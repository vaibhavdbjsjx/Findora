# FindoraAI — run it on a new laptop (Windows)

| Folder | What it is |
|---|---|
| `findora-backend` | FastAPI server (port 8000): login, Vision, Memory, PostgreSQL |
| `findora-frontend` | React app (port 5173) |
| `findora-vision` | AI model code + model files (loaded by the backend) |
| `findora-memory` | memory/search code (loaded by the backend) |

## 1. Install these once

1. **Python 3.11** — https://www.python.org/downloads/release/python-3119/
   tick **"Add python.exe to PATH"** during install.
2. **Node.js 20 or newer (LTS)** — https://nodejs.org
3. **PostgreSQL** — https://www.postgresql.org/download/windows/
   remember the password you give the `postgres` user; keep port `5432`.

## 2. Get the project

**From GitHub** (needs Git with Git LFS — included in Git for Windows):

```
git lfs install
git clone https://github.com/kavyaprabhu07/object-finder.git
```

The AI model files are stored with Git LFS, so they download automatically. The `.env` files,
`node_modules` and `venv` are not on GitHub — steps 4 and 5 create them.

**Or copy it by hand:**

Copy the whole project folder (USB / zip / Google Drive), **but leave out these folders** —
they only work on the laptop that created them and are rebuilt in step 4:

- `findora-backend\venv`
- `node_modules`, `findora-frontend\node_modules`

Make sure `findora-vision\models` **is** copied (the AI model files live there).
Without the skipped folders the copy is about **260 MB** (the `venv` alone would add 1.8 GB).

## 3. Create the database

Open **SQL Shell (psql)** from the Start menu (press Enter for the defaults, then type your password) and run:

```sql
CREATE DATABASE object_finder;
```

The tables are created automatically when the backend starts.

## 4. Install everything

Open a terminal (PowerShell / Command Prompt / Terminal) in the project folder and run:

```
npm run setup
```

or on Windows, double-click `setup.bat`. This creates `findora-backend/venv`, installs all Python and JavaScript packages, and creates `.env` files from `.env.example` if missing.

## 5. Settings

- `findora-backend\.env` — set your PostgreSQL password in `DATABASE_URL`:
  ```
  DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/object_finder
  ```
  If the file is missing, copy `.env.example` to `.env` first.
  If the password has `@` or `#`, write them as `%40` and `%23`.
- `findora-frontend\.env` — normally nothing to change (copy `.env.example` to `.env` if missing).

## 6. Run

```
npm run dev
```

or on Windows, double-click `run.bat` (or `start-findora.bat`). Wait 30–60 s for `[backend] Application startup complete`, then open
**http://localhost:5173**, click **Create an account**, and you're in.

From a phone on the same Wi-Fi open `http://<laptop-ip>:5173` (the IP is printed by Vite as "Network").

Stop with **Ctrl+C**. If it says a port is in use: `npm run stop`, then `npm run dev` again.

## Share it and install it as an app

```
npm run share
```

or double-click `share-findora.bat`. It builds the app, starts everything and prints a public link like
`https://some-words.trycloudflare.com` together with the **invite code** new people need to sign up
(`SIGNUP_CODE` in `findora-backend\.env`, change it any time). The first run downloads Cloudflare's
`cloudflared` tool into `tools\bin` (~60 MB).

- **Install on Android / Chrome / Edge:** open the link → **Install app** button in FindOra (or browser menu → Install app).
- **Install on iPhone / iPad:** open the link in Safari → Share → **Add to Home Screen**.
- The link works only while that window is open, and it **changes every time** you run `npm run share`.
- Camera, GPS and installing need https, which the link has. On plain `http://<laptop-ip>:5173` they don't work on phones.
- **If the link doesn't open** ("site can't be reached"): some internet providers block `trycloudflare.com`.
  On the phone turn on Settings → Network → **Private DNS** → `one.one.one.one`; in Chrome on a computer,
  Settings → Privacy → **Use secure DNS**.

## Location (GPS)

On the Camera page turn on **Save my location (GPS)** and allow location when the browser asks.
Every memory saved while it's on also stores where your phone/laptop was. Home shows those items **on a map**,
and Home and History have **Open in Maps** links. It's off by default and only works while the Camera page is open.

## Problems

| Message | Fix |
|---|---|
| `password authentication failed` | wrong password in `findora-backend\.env` |
| `database "object_finder" does not exist` | do step 3 |
| `connection refused` (port 5432) | start PostgreSQL: Win+R → `services.msc` → postgresql → Start |
| `py: No suitable Python runtime found` during setup | install Python **3.11** (step 1) |
| white screen in the browser | press **Ctrl+Shift+R** |

## Moving your saved memories too (optional)

New laptops start with an empty history. To bring the old data along, on the old laptop:

```
"C:\Program Files\PostgreSQL\18\bin\pg_dump" -U postgres -d object_finder -f findora.sql
```

and copy `findora.sql` plus the folders `findora-memory\data\media` and `findora-backend\uploads`. On the new laptop,
after step 3:

```
"C:\Program Files\PostgreSQL\<version>\bin\psql" -U postgres -d object_finder -f findora.sql
```
