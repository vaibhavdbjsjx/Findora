@echo off
REM Starts the whole FindoraAI app in one window: backend (Vision + Memory + PostgreSQL) and the React app.
REM Settings: findora-backend\.env and findora-frontend\.env.   First time on a new PC: npm run setup
cd /d "%~dp0"
if not exist node_modules call npm install
start "" cmd /c "timeout /t 45 >nul && start http://localhost:5173"
npm run dev
