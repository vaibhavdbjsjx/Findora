"""Database schema (SQLAlchemy 2.0). Works with SQLite (default), PostgreSQL and MySQL.

    items            one row per personal item per user (keys, wallet, ...)
    cameras          one row per camera / room
    sightings        the object memory: where & when an item was seen / put down / picked up
                     (consecutive sightings at the same place are merged into one row)
    ingested_events  idempotency log: every event_id is stored once, so retries never duplicate data
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Item(Base):
    __tablename__ = "items"
    __table_args__ = (UniqueConstraint("user_id", "label", name="uq_item_user_label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True, default="default")
    label: Mapped[str] = mapped_column(String(64))
    display_name: Mapped[str] = mapped_column(String(64))
    category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)  # "keys" for "Car key"
    icon: Mapped[str] = mapped_column(String(16), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime)
    last_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    sightings_count: Mapped[int] = mapped_column(Integer, default=0)

    sightings: Mapped[list["Sighting"]] = relationship(back_populates="item", cascade="all, delete-orphan", passive_deletes=True)


class Camera(Base):
    __tablename__ = "cameras"
    __table_args__ = (UniqueConstraint("user_id", "camera_id", name="uq_camera_user_cam"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True, default="default")
    camera_id: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime)
    last_event_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class Sighting(Base):
    __tablename__ = "sightings"
    __table_args__ = (Index("ix_sighting_user_item_time", "user_id", "item_id", "last_seen"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True, default="default")
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), index=True)
    camera_pk: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True)
    event_type: Mapped[str] = mapped_column(String(16), index=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime, index=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime, index=True)
    observations: Mapped[int] = mapped_column(Integer, default=1)
    confidence: Mapped[float] = mapped_column(Float)
    bbox: Mapped[list] = mapped_column(JSON)
    frame_width: Mapped[int] = mapped_column(Integer)
    frame_height: Mapped[int] = mapped_column(Integer)
    near_hand: Mapped[bool] = mapped_column(Boolean, default=False)
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    anchor: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    relation: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    region: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    location_text: Mapped[str] = mapped_column(String(160), default="")
    gps_lat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gps_lon: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gps_accuracy_m: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    snapshot_path: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    crop_path: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    thumb_path: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    source: Mapped[str] = mapped_column(String(64), default="findora-vision")
    extra: Mapped[dict] = mapped_column(JSON, default=dict)

    item: Mapped[Item] = relationship(back_populates="sightings")
    camera: Mapped[Camera] = relationship()


class IngestedEvent(Base):
    __tablename__ = "ingested_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sighting_id: Mapped[Optional[int]] = mapped_column(ForeignKey("sightings.id", ondelete="SET NULL"), nullable=True)
    received_at: Mapped[datetime] = mapped_column(DateTime)
