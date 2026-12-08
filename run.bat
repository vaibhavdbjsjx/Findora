@echo off
setlocal
cd /d "%~dp0"
echo.
echo  === Starting FindoraAI ===
echo.

if not exist findora-backend\venv\Scripts\python.exe (
  echo  ERROR: findora-backend\venv is missing. Run setup.bat first.
  pause
  exit /b 1
)
if not exist node_modules (
  echo  ERROR: node_modules is missing. Run setup.bat first.
  pause
  exit /b 1
)
if not exist findora-backend\.env (
  echo  Creating findora-backend\.env from .env.example ...
  copy findora-backend\.env.example findora-backend\.env >nul
  echo  WARNING: Check DATABASE_URL password in findora-backend\.env if PostgreSQL fails to connect.
)
if not exist findora-frontend\.env (
  copy findora-frontend\.env.example findora-frontend\.env >nul
)
if not exist findora-vision\models\findora-yoloe26l.onnx (
  echo  ERROR: findora-vision\models\findora-yoloe26l.onnx is missing.
  pause
  exit /b 1
)

call findora-backend\venv\Scripts\activate.bat
start "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 90; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/' -TimeoutSec 2; if ($r.StatusCode -eq 200) { break } } catch {}; Start-Sleep -Seconds 1 }; Start-Process 'http://localhost:5173'"
npm run dev
