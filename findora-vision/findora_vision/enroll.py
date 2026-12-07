"""Register your personal items ("My Items") and draw named zones.

    python -m findora_vision enroll --name "Car key"   --category keys   photo1.jpg photo2.jpg
    python -m findora_vision enroll --name "House key" --category keys   --camera      (hold it in front of the camera)
    python -m findora_vision items                     (list)      items --remove car_key
    python -m findora_vision zones                     (draw "key hook", "shoe rack"... on the camera image)
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2
import numpy as np

from .config import VisionConfig, Zone, parse_source, resolve_path, save_zones
from .detector import Detection, Detector
from .reid import ItemRegistry, square_crop

log = logging.getLogger("findora.enroll")


def best_detection(dets: list[Detection], category: str) -> Optional[Detection]:
    cands = [d for d in dets if d.label == category]
    if not cands:
        return None
    # confident AND reasonably large wins (the item the photo is "about")
    return max(cands, key=lambda d: d.confidence * (1.0 + 0.5 * min(1.0, ((d.box[2] - d.box[0]) * (d.box[3] - d.box[1])) ** 0.5 / 400.0)))


def _separate(dets: list[Detection], overlap: float = 0.3) -> list[Detection]:
    """Group overlapping boxes (the same object detected twice) and return one per physical object."""
    from .geometry import iou

    groups: list[Detection] = []
    for d in sorted(dets, key=lambda x: -x.confidence):
        if not any(iou(d.box, g.box) >= overlap for g in groups):
            groups.append(d)
    return groups


def crops_from_images(detector: Detector, category: str, images: list[tuple[str, np.ndarray]], any_object: bool = False) -> tuple[list[np.ndarray], list[dict], list[dict]]:
    """Crop the item out of each photo.

    any_object=False (default): the detector must find `category` in the photo; other photos are
    rejected (protects the fingerprint from wrong photos).
    any_object=True: the user confirmed the photos show their item. Used when the detector does not
    recognise the category (a wristwatch is usually detected as "keys"): the main object it found is
    used, or the middle of the photo if it found nothing.
    """
    crops, accepted, rejected = [], [], []
    for name, img in images:
        if img is None:
            rejected.append({"file": name, "reason": "not a readable image"})
            continue
        dets = detector.detect(img)
        d = best_detection(dets, category)
        if d is None and any_object:
            targets = [x for x in dets if x.kind == "target"]
            if len(_separate(targets)) > 1:
                # Two different things in the photo: we can't know which one is the user's item, and a
                # wrong guess would teach the fingerprint the wrong object.
                rejected.append({"file": name, "reason": "more than one item in this photo — take a photo with only this item in it"})
                continue
            d = max(targets, key=lambda x: x.confidence * ((x.box[2] - x.box[0]) * (x.box[3] - x.box[1])) ** 0.5) if targets else None
            if d is None:
                h, w = img.shape[:2]
                crops.append(square_crop(img, [w * 0.15, h * 0.15, w * 0.85, h * 0.85]))
                accepted.append({"file": name, "confidence": 0.0, "found_as": "middle of the photo"})
                continue
        if d is None:
            rejected.append({"file": name, "reason": f"no {category} found in this photo — fill more of the frame with the item"})
            continue
        crops.append(square_crop(img, d.box))
        accepted.append({"file": name, "confidence": round(d.confidence, 3), "found_as": d.label})
    return crops, accepted, rejected


def enroll_photos(registry: ItemRegistry, detector: Detector, name: str, category: str, images: list[tuple[str, np.ndarray]], item_id: Optional[str] = None,
                  any_object: bool = False):
    if category not in detector.labels_of_kind("target"):
        raise ValueError(f"category must be one of: {', '.join(detector.labels_of_kind('target'))}")
    crops, accepted, rejected = crops_from_images(detector, category, images, any_object=any_object)
    if not crops:
        raise ValueError("no usable photo: " + "; ".join(f"{r['file']}: {r['reason']}" for r in rejected))
    item = registry.add_views(item_id, crops) if item_id else registry.add(name, category, crops)
    return item, accepted, rejected


def enroll_from_camera(cfg: VisionConfig, registry: ItemRegistry, detector: Detector, name: str, category: str, source=None, seconds: float = 6.0, show: bool = True):
    """Hold the item in front of the camera and turn it slowly; ~8 views are captured."""
    from .sources import VideoSource

    src = parse_source(source if source is not None else cfg.camera.source)
    crops: list[np.ndarray] = []
    last = 0.0
    print(f"Hold your {name} in front of the camera and slowly turn it ({seconds:.0f} s). Press Q to stop early.")
    with VideoSource(src, cfg.camera.width, cfg.camera.height, cfg.camera.flip, cfg.camera.rotate) as cam:
        end = time.time() + seconds
        while time.time() < end and len(crops) < 10:
            ok, frame, _ = cam.read(timeout=5.0)
            if not ok:
                continue
            d = best_detection(detector.detect(frame), category)
            view = frame.copy()
            if d is not None:
                x1, y1, x2, y2 = [int(v) for v in d.box]
                cv2.rectangle(view, (x1, y1), (x2, y2), (87, 119, 217), 3)
                if time.time() - last >= 0.45:
                    crops.append(square_crop(frame, d.box))
                    last = time.time()
            cv2.putText(view, f"{name}: {len(crops)} views", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.0, (87, 119, 217), 2, cv2.LINE_AA)
            if show:
                cv2.imshow("Findora - register item", view)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    if show:
        cv2.destroyAllWindows()
    if len(crops) < 2:
        raise RuntimeError(f"only {len(crops)} view(s) of the {category} were captured — move closer / improve the light and try again")
    return registry.add(name, category, crops)


def draw_zones(cfg: VisionConfig, source=None) -> list[Zone]:
    """Draw rectangles on a camera frame and name them (stored in config/zones.yaml)."""
    from .sources import VideoSource

    src = parse_source(source if source is not None else cfg.camera.source)
    with VideoSource(src, cfg.camera.width, cfg.camera.height, cfg.camera.flip, cfg.camera.rotate) as cam:
        ok, frame = False, None
        for _ in range(30):
            ok, frame, _ = cam.read(timeout=5.0)
            if ok:
                break
    if not ok:
        raise RuntimeError("could not read a frame from the camera")
    h, w = frame.shape[:2]
    print("Draw a box around each place (key hook, shoe rack, TV unit...). ENTER/SPACE confirms a box, ESC when done.")
    rois = cv2.selectROIs("Findora - draw zones (ESC when done)", frame, showCrosshair=False)
    cv2.destroyAllWindows()
    zones: list[Zone] = []
    for i, (x, y, bw, bh) in enumerate(rois if rois is not None else []):
        name = input(f"Name for box {i + 1} (e.g. key hook): ").strip() or f"zone {i + 1}"
        rel = input("  relation [on/in/near/at] (Enter = on): ").strip().lower() or "on"
        zones.append(Zone(name=name, box=[x / w, y / h, (x + bw) / w, (y + bh) / h], relation=rel if rel in ("on", "in", "near", "at") else "on"))
    save_zones(cfg.camera.camera_id, zones)
    print(f"Saved {len(zones)} zone(s) for camera '{cfg.camera.camera_id}' in config/zones.yaml")
    return zones


_ = resolve_path
