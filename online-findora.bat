@echo off
REM Puts the FindOra backend on this laptop online for the web app on Vercel.
REM Keep this window open while people use the app. Ctrl+C takes it offline.
cd /d "%~dp0"
if not exist node_modules call npm install
npm run online
pause
