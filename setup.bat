@echo off
setlocal
cd /d "%~dp0"
echo.
echo  === FindoraAI Setup (Windows) ===
echo.

where node >nul 2>nul
if errorlevel 1 (
  echo  ERROR: Node.js 20+ was not found on PATH.
  echo  Install it from https://nodejs.org and re-run setup.bat.
  pause
  exit /b 1
)

set "PY="
for %%v in (3.11 3.12 3.13 3.10) do (
  if not defined PY (
    py -%%v -c "import sys" >nul 2>nul && set "PY=py -%%v"
  )
)
if not defined PY (
  python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo  ERROR: Python 3.10-3.13 (recommended: 3.11) was not found on PATH.
  echo  Install Python 3.11 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
echo  Using Python: %PY%

if not exist node_modules (
  call npm install || (echo  ERROR: root npm install failed & pause & exit /b 1)
)
call npm --prefix findora-frontend install || (echo  ERROR: frontend npm install failed & pause & exit /b 1)

if not exist findora-backend\venv (
  echo  Creating Python virtual environment in findora-backend\venv ...
  %PY% -m venv findora-backend\venv || (echo  ERROR: could not create venv & pause & exit /b 1)
)
call findora-backend\venv\Scripts\activate.bat || (echo  ERROR: could not activate venv & pause & exit /b 1)
python -m pip install --upgrade pip
pip install -r findora-backend\requirements.txt || (echo  ERROR: pip install failed & pause & exit /b 1)

if not exist findora-backend\.env copy findora-backend\.env.example findora-backend\.env >nul
if not exist findora-frontend\.env copy findora-frontend\.env.example findora-frontend\.env >nul

echo.
echo  Verifying Findora Vision model and imports ...
python -c "import fastapi, sqlalchemy, onnxruntime, mediapipe, findora_vision, findora_memory; from findora_vision.config import VisionConfig, resolve_path; cfg=VisionConfig.load(); p=resolve_path(cfg.model.path); assert p.exists() and p.stat().st_size > 1000000, f'Model missing or LFS pointer: {p}'; print('  Model verified:', p)" || (
  echo  WARNING: Verification failed. Check findora-vision\models\ and Python packages above.
  pause
  exit /b 1
)

echo.
echo  === Setup complete ===
echo  1. Make sure PostgreSQL is running and database "object_finder" exists.
echo  2. Edit findora-backend\.env and set your PostgreSQL password in DATABASE_URL.
echo  3. Run run.bat (or npm run dev) to start FindoraAI.
echo.
pause
