#!/usr/bin/env bash
# findora_memory setup (macOS / Linux)
set -e
cd "$(dirname "$0")"
echo; echo " === findora_memory setup ==="; echo
PY=""
for v in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$v" >/dev/null 2>&1 && "$v" -c 'import sys; assert sys.version_info >= (3,10)' 2>/dev/null; then PY="$v"; break; fi
done
if [ -z "$PY" ]; then echo " Python 3.10+ not found. Install Python 3.12 from https://www.python.org/downloads/"; exit 1; fi
echo " Using: $PY ($($PY --version))"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
echo
echo " Running self-check..."
python -m pytest -p no:cacheprovider || true
echo
echo " Setup complete. Activate with:  source .venv/bin/activate"
echo " In VS Code: Cmd/Ctrl+Shift+P → 'Python: Select Interpreter' → .venv"
