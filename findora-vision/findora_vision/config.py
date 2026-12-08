"""Configuration for Findora Vision.

Values come from config/vision.yaml (all keys optional) and can be overridden
from the command line. Paths are resolved relative to the project folder, so
the app works no matter which directory VS Code runs it from.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "vision.yaml"


class Zone(BaseModel):
    """A named place in the camera view, e.g. the key hook. box = [x1, y1, x2, y2] as fractions (0-1) of the frame."""

    name: str = Field(..., min_length=1, max_length=48)
    box: list[float] = Field(..., min_length=4, max_length=4)
    relation: Literal["on", "in", "near", "at"] = "on"


class CameraConfig(BaseModel):
    source: Union[int, str] = 0
    camera_id: str = "cam-1"
    camera_name: str = "Living Room"
    width: int = 1280
    height: int = 720
    flip: bool = False
    rotate: Literal[0, 90, 180, 270] = 0
    zones: list[Zone] = Field(default_factory=list)  # filled from config/zones.yaml (python -m findora_vision zones)


class MyItemsConfig(BaseModel):
    """Personal item recognition (your car key vs your house key) with the DINOv2 item-fingerprint model."""

    enabled: bool = True
    model_path: str = "models/item_embedder.onnx"
    registry_path: str = "data/my_items.json"
    threshold: float = 0.66  # minimum similarity to call it one of your registered items (calibrated on real photos)
    margin: float = 0.04  # best match must beat the second best by this much
    recheck_seconds: float = 1.5  # re-verify a tracked item's identity this often
    # Compare detections with registered items of EVERY category, so a registered watch that the
    # detector calls "keys" is corrected to the watch.
    cross_category: bool = True
    # Changing the detector's category (keys -> watch) needs this much MORE similarity than the
    # normal threshold, so a phone is not relabelled as a registered watch on a weak match.
    cross_category_extra: float = 0.06
    # Only remember things that match one of your registered items (ignores look-alike clutter).
    # Can also be switched per camera session from the app.
    only_registered: bool = False


class ModelConfig(BaseModel):
    # "auto" = the most accurate model (YOLOE-26 Large) when this computer can run it live,
    # otherwise YOLOE-26 Medium. Or give an explicit path to an .onnx file.
    path: str = "models/findora-yoloe26l.onnx"
    large: str = "models/findora-yoloe26l.onnx"
    medium: str = "models/findora-yoloe26m.onnx"
    max_live_ms: float = 380.0  # if Large is slower than this per frame, live mode uses Medium
    photo_path: str = "models/findora-yoloe26l.onnx"  # single photos always get the most accurate model
    labels: Optional[str] = None  # defaults to <model>.json
    threads: int = 0  # 0 = let onnxruntime decide
    providers: Literal["auto", "cpu"] = "auto"  # auto = CUDA / DirectML / CoreML when available


class DetectionConfig(BaseModel):
    conf: float = 0.25
    iou: float = 0.5
    class_conf: dict[str, float] = Field(default_factory=dict)  # per-label overrides
    # Which personal items to report. Others (remote, earbuds, glasses, bag) are ignored: in real rooms
    # they were almost always mistakes (a mouse or cream tube called "TV remote"). Empty = all.
    look_for: list[str] = Field(default_factory=lambda: ["keys", "wallet", "phone", "bottle", "watch"])
    max_detections: int = 100
    hand_zoom: bool = True  # second high-resolution pass inside each hand area (small items!)
    hand_zoom_scale: float = 2.4  # hand box grown by this factor for the zoom crop
    hand_zoom_min_px: int = 192  # never zoom into a crop smaller than this
    hand_zoom_max: int = 2  # at most this many zoom passes per frame
    refine_with_large: bool = True  # if live video uses the Medium model, re-check the area around the hands with Large
    refine_interval_seconds: float = 0.3  # how often the Large re-check may run (keeps it fast on CPUs)
    low_light_boost: bool = True  # brighten dark frames (CLAHE) before detection
    low_light_threshold: float = 70.0  # mean brightness (0-255) below which the boost is applied


class HandsConfig(BaseModel):
    backend: Literal["auto", "mediapipe", "detector", "none"] = "auto"
    model_path: str = "models/hand_landmarker.task"
    max_hands: int = 2
    min_confidence: float = 0.5


class InteractionConfig(BaseModel):
    hand_only: bool = True  # project requirement: only care about objects handled by a hand
    wearable: bool = False  # first-person camera on the chest/shirt: only YOUR hands (entering from the bottom) count
    own_hand_bottom: float = 0.55  # wearable: a hand must reach below this fraction of the frame height
    own_hand_min_size: float = 0.10  # wearable: and be at least this big (fraction of frame height)
    hand_zone_scale: float = 1.5  # hand box is grown by this factor to form the "hand area"
    near_overlap: float = 0.25  # fraction of the object box that must be inside the hand area
    fingertip_ratio: float = 0.35  # or: a fingertip within this * hand size of the object
    confirm_frames: int = 3  # frames an object must be near a hand to count as "picked up"
    settle_seconds: float = 0.8  # object must rest this long away from the hand to count as "put down"
    still_ratio: float = 0.02  # max movement (fraction of frame diagonal) to count as resting
    lost_seconds: float = 1.5  # unseen this long while held -> "carried away"
    seen_interval_seconds: float = 30.0  # throttle for periodic "seen" events per object


class TrackerConfig(BaseModel):
    high_conf: float = 0.4
    match_iou: float = 0.2
    min_hits: int = 2
    max_age_seconds: float = 2.0


class PrivacyConfig(BaseModel):
    blur_faces: bool = True
    blur_preview: bool = True  # also blur faces in the live preview window / stream
    snapshot_max_width: int = 960
    jpeg_quality: int = 85


class MemoryConfig(BaseModel):
    enabled: bool = True
    url: str = "http://127.0.0.1:8001/memory/events"
    api_key: Optional[str] = None
    user_id: str = "default"
    jsonl_path: str = "data/events.jsonl"  # local backup log of every event


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8002
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class VisionConfig(BaseModel):
    camera: CameraConfig = Field(default_factory=CameraConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    hands: HandsConfig = Field(default_factory=HandsConfig)
    interaction: InteractionConfig = Field(default_factory=InteractionConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    my_items: MyItemsConfig = Field(default_factory=MyItemsConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "VisionConfig":
        p = Path(path) if path else DEFAULT_CONFIG
        if not p.is_absolute() and not p.exists():
            p = PROJECT_ROOT / p
        data = {}
        if p.exists():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        elif path:
            raise FileNotFoundError(f"config file not found: {p}")
        cfg = cls.model_validate(data)
        cfg.camera.zones = cfg.camera.zones or load_zones(cfg.camera.camera_id)
        return cfg


ZONES_FILE = PROJECT_ROOT / "config" / "zones.yaml"


def _zones_map(path: Path = ZONES_FILE) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def room_zone_key(camera_name: Optional[str] = None, camera_id: Optional[str] = None) -> str:
    """Stable key in zones.yaml: prefer normalized room name ('room:living_room') so phone & laptop share spots."""
    if camera_name and str(camera_name).strip():
        slug = "_".join(str(camera_name).strip().lower().split())
        return f"room:{slug}"
    return (camera_id or "cam-1").strip() or "cam-1"


def load_zones(camera_id: str, path: Path = ZONES_FILE) -> list[Zone]:
    """Zones are stored per camera/room in config/zones.yaml:  {cam-1: [{name: key hook, box: [...]}, ...]}"""
    data = _zones_map(path)
    return [Zone.model_validate(z) for z in (data.get(camera_id) or [])]


def load_zones_for(camera_id: str, camera_name: Optional[str] = None, path: Path = ZONES_FILE) -> list[Zone]:
    """Look up zones for the room first, falling back to camera_id."""
    data = _zones_map(path)
    if camera_name:
        rkey = room_zone_key(camera_name, camera_id)
        if rkey in data:
            return [Zone.model_validate(z) for z in (data.get(rkey) or [])]
    return [Zone.model_validate(z) for z in (data.get(camera_id) or [])]


def load_all_zones(path: Path = ZONES_FILE) -> dict[str, list[Zone]]:
    data = _zones_map(path)
    return {k: [Zone.model_validate(z) for z in (v or [])] for k, v in data.items()}


def save_zones(camera_id: str, zones: list[Zone], path: Path = ZONES_FILE) -> None:
    data = _zones_map(path)
    if zones:
        data[camera_id] = [z.model_dump() for z in zones]
    else:
        data.pop(camera_id, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Named places per room/camera. box = [x1, y1, x2, y2] as fractions of the frame.\n"
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def resolve_path(p: str | Path) -> Path:
    """Resolve a path from the config relative to the project folder."""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def parse_source(src: Union[int, str]) -> Union[int, str]:
    """'0' -> 0 (webcam index); URLs and file paths stay strings."""
    if isinstance(src, int):
        return src
    s = str(src).strip()
    if s.isdigit():
        return int(s)
    return s
