@echo off
REM Shares FindOra with a public https link (installable app on phones and computers).
REM The link is printed in this window. Close the window or press Ctrl+C to stop sharing.
cd /d "%~dp0"
if not exist node_modules call npm install
npm run share
pause
