@echo off
setlocal
cd /d "%~dp0"
echo.
echo  === findora_memory setup (Windows) ===
echo.
set "PY="
for %%v in (3.12 3.11 3.13 3.10) do (
  if not defined PY (
    py -%%v -c "import sys" >nul 2>nul && set "PY=py -%%v"
  )
)
if not defined PY (
  python -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo  Python 3.10+ was not found. Install Python 3.12 from https://www.python.org/downloads/
  echo  and tick "Add python.exe to PATH" during installation, then run setup.bat again.
  pause
  exit /b 1
)
echo  Using: %PY%
if not exist .venv (
  %PY% -m venv .venv || (echo  Could not create the virtual environment & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-dev.txt || (echo. & echo  Installing packages failed - check your internet connection and run setup.bat again. & pause & exit /b 1)
echo.
echo  Running self-check...
python -m pytest -p no:cacheprovider
echo.
echo  Setup complete. In VS Code: Ctrl+Shift+P - "Python: Select Interpreter" - choose .venv
echo.
pause
