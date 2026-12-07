"""Shared data contract between Findora Vision (Kavana) and Findora Memory (Megha).

This exact file also ships inside the findora-vision package
(findora_vision/contracts.py). If you change one, change the other.

A DetectionEvent is emitted by the vision engine whenever something worth
remembering happens to a personal item (picked up, put down, seen, carried
away). The memory service stores it and answers questions about it.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

CONTRACT_VERSION = "1.2"  # 1.2: optional gps

EventType = Literal["seen", "picked_up", "put_down", "carried_away"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class LocationInfo(BaseModel):
    """Where in the scene the item was. Everything is optional except the description."""

    anchor: Optional[str] = Field(None, description="Furniture the item is on/near, e.g. 'table'")
    relation: Optional[Literal["on", "near", "in"]] = Field(None, description="Spatial relation to the anchor")
    region: Optional[str] = Field(None, description="Coarse position in the camera view, e.g. 'bottom left'")
    description: str = Field("", description="Human readable, e.g. 'on the table'")


class GeoPoint(BaseModel):
    """GPS position of the camera device when the item was seen (only if the user allowed it)."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    accuracy_m: Optional[float] = Field(None, ge=0.0, description="Accuracy radius in metres, as reported by the device")


class DetectionEvent(BaseModel):
    contract_version: str = CONTRACT_VERSION
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=8, max_length=64)
    event_type: EventType = "seen"
    label: str = Field(..., min_length=1, max_length=64, description="Item label: a category ('keys') or a registered personal item ('car_key')")
    display_name: Optional[str] = Field(None, max_length=64, description="Human name, e.g. 'Car key'")
    category: Optional[str] = Field(None, max_length=64, description="Detector category ('keys') when label is a personal item")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[float] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2] in frame pixels")
    frame_width: int = Field(..., gt=0)
    frame_height: int = Field(..., gt=0)
    track_id: Optional[int] = None
    near_hand: bool = False
    camera_id: str = Field("cam-1", min_length=1, max_length=64)
    camera_name: str = Field("Camera", min_length=1, max_length=64)
    location: LocationInfo = Field(default_factory=LocationInfo)
    gps: Optional[GeoPoint] = Field(None, description="Device GPS position (contract 1.2+, optional)")
    timestamp: datetime = Field(default_factory=utcnow)
    user_id: str = Field("default", min_length=1, max_length=64)
    snapshot_jpeg_b64: Optional[str] = Field(None, description="Privacy-filtered full frame (JPEG, base64)")
    crop_jpeg_b64: Optional[str] = Field(None, description="Close-up crop of the item (JPEG, base64)")
    source: str = "findora-vision"
    extra: dict = Field(default_factory=dict)

    @field_validator("label", "category")
    @classmethod
    def _norm_label(cls, v: Optional[str]) -> Optional[str]:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("timestamp")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        # Naive timestamps are assumed to be UTC.
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)

    @field_validator("bbox")
    @classmethod
    def _bbox_ok(cls, v: list[float]) -> list[float]:
        x1, y1, x2, y2 = v
        if x2 < x1 or y2 < y1:
            raise ValueError("bbox must be [x1, y1, x2, y2] with x2>=x1 and y2>=y1")
        return [float(x) for x in v]
