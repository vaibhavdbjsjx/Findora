"""Database engine and sessions."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from .models import Base


def make_engine(db_url: str) -> Engine:
    if db_url.startswith("sqlite"):
        if db_url.startswith("sqlite:///") and ":memory:" not in db_url:
            Path(db_url[len("sqlite:///") :]).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(db_url, connect_args={"check_same_thread": False, "timeout": 30})

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")  # readers never block the writer
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

        return engine
    return create_engine(db_url, pool_pre_ping=True)


class Database:
    def __init__(self, db_url: str):
        self.url = db_url
        self.engine = make_engine(db_url)
        self._factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        Base.metadata.create_all(self.engine)
        self._migrate()

    def _migrate(self) -> None:
        """Upgrade databases created by older versions in place (no data loss)."""
        cols = {c["name"] for c in inspect(self.engine).get_columns("items")}
        sg_cols = {c["name"] for c in inspect(self.engine).get_columns("sightings")}
        with self.engine.begin() as conn:
            if "category" not in cols:
                conn.execute(text("ALTER TABLE items ADD COLUMN category VARCHAR(64)"))
            # contract 1.2: optional GPS position of the camera device
            for col in ("gps_lat", "gps_lon", "gps_accuracy_m"):
                if col not in sg_cols:
                    conn.execute(text(f"ALTER TABLE sightings ADD COLUMN {col} FLOAT"))

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self._factory()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def dispose(self) -> None:
        self.engine.dispose()
