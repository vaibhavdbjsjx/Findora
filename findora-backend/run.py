"""Start the FindoraAI backend with HOST/PORT/RELOAD from .env:   venv\\Scripts\\python run.py

RELOAD=true restarts the server automatically when a .py file in this folder changes
(each restart reloads the AI models, ~30-60 s).
"""
import os
from pathlib import Path

import uvicorn

import database  # noqa: F401  (loads .env)

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    reload = os.getenv("RELOAD", "false").lower() in ("1", "true", "yes", "on")
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=reload,
        reload_dirs=[str(here)] if reload else None,
        reload_includes=["*.py", ".env"] if reload else None,
        reload_excludes=["venv/*", "uploads/*", "*.db*", "*.log", ".session_secret"] if reload else None,
    )
