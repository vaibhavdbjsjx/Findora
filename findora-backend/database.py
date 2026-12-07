import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# Settings come from findora-backend/.env (copy .env.example).
# override=True: when the auto-reload restarts the server after a .env edit, the new values must win over
# the old ones the restarting process inherited.
load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

# PostgreSQL connection.
# Format: postgresql+psycopg2://USER:PASSWORD@HOST:PORT/DATABASE
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not set — copy findora-backend/.env.example to .env and fill it in")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
