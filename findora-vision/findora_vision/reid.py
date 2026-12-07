"""Personal item recognition — "which keys are these?" (car key vs house key vs bike key).

The detector only knows *categories* ("keys", "wallet"). To tell YOUR individual
items apart we register them once ("My Items") and recognise them later with an
item fingerprint:

  * DINOv2 ViT-S/14 (Meta, self-supervised) image embedding — excellent at
    instance-level similarity (shape, texture, key-fob buttons, keyring...),
    exported to a 22 MB int8 ONNX model (tools/build_embedder.py),
  * plus an HSV colour histogram (black wallet vs brown wallet).

Registration: 1-5 photos (or a few seconds in front of the camera) per item.
Several views + mirrored copies are stored as prototypes. A detection is
assigned to the registered item of the same category with the highest
similarity if it passes an absolute threshold AND beats the runner-up by a
margin — otherwise it stays the generic category (never a wrong guess).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

log = logging.getLogger("findora.reid")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224
W_EMB, W_HIST = 0.85, 0.15


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return s[:48] or "item"


def square_crop(frame: np.ndarray, box: Sequence[float], grow: float = 1.15) -> np.ndarray:
    """Square crop around a box with a little context (what the fingerprint looks at)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * grow / 2
    half = max(half, 12)
    a, b = int(max(0, cx - half)), int(max(0, cy - half))
    c, d = int(min(w, cx + half)), int(min(h, cy + half))
    crop = frame[b:d, a:c]
    return crop if crop.size else frame


def color_hist(crop: np.ndarray) -> np.ndarray:
    """HSV histogram of the centre of the crop (where the item is), L1-normalised."""
    h, w = crop.shape[:2]
    c = crop[int(h * 0.15) : int(h * 0.85) or 1, int(w * 0.15) : int(w * 0.85) or 1]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    s = hist.sum()
    return hist / s if s > 0 else hist


def hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram intersection in [0, 1]."""
    return float(np.minimum(a, b).sum())


class ItemEmbedder:
    def __init__(self, model_path: str | Path, threads: int = 0):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"item fingerprint model not found: {self.model_path}")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = threads
        # int8 model: the CPU provider is the fastest and most compatible choice everywhere.
        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()
        self.last_ms = 0.0

    @staticmethod
    def preprocess(crop: np.ndarray) -> np.ndarray:
        h, w = crop.shape[:2]
        side = max(h, w)
        canvas = np.full((side, side, 3), 128, dtype=np.uint8)
        canvas[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = crop
        img = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((img - MEAN) / STD).transpose(2, 0, 1)

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 384), dtype=np.float32)
        batch = np.stack([self.preprocess(c) for c in crops]).astype(np.float32)
        t0 = time.perf_counter()
        with self._lock:
            out = self.session.run(None, {self.input_name: batch})[0]
        self.last_ms = (time.perf_counter() - t0) * 1000
        if out.shape[1] == 768:
            # The model returns [CLS | mean patch token]. Calibration on real photos showed the
            # mean patch part separates *individual* objects best (same wallet 0.76 vs a
            # different wallet 0.66), so that is the fingerprint we use.
            out = out[:, 384:]
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return (out / np.maximum(norm, 1e-9)).astype(np.float32)


@dataclass
class MyItem:
    id: str
    name: str
    category: str
    embeddings: list = field(default_factory=list)  # list[list[float]] prototypes
    hists: list = field(default_factory=list)
    views: int = 0
    created_at: str = ""
    photo: Optional[str] = None  # relative path of a thumbnail

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "category": self.category, "views": self.views, "created_at": self.created_at, "has_photo": bool(self.photo)}


@dataclass
class Match:
    item: Optional[MyItem]
    score: float
    margin: float
    runner_up: float = 0.0


class ItemRegistry:
    """Your registered personal items, stored in data/my_items.json (+ thumbnails)."""

    def __init__(self, path: str | Path, embedder: Optional[ItemEmbedder], threshold: float = 0.62, margin: float = 0.03):
        self.path = Path(path)
        self.photo_dir = self.path.parent / "my_items"
        self.embedder = embedder
        self.threshold = threshold
        self.margin = margin
        self._lock = threading.RLock()
        self.items: dict[str, MyItem] = {}
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.version = 0
        self.load()

    # ------------------------------------------------------------------ persistence
    def load(self) -> None:
        with self._lock:
            self.items.clear()
            if self.path.exists():
                try:
                    data = json.loads(self.path.read_text(encoding="utf-8"))
                    for d in data.get("items", []):
                        self.items[d["id"]] = MyItem(**d)
                except Exception as exc:  # corrupted file -> start empty, keep a backup
                    log.error("could not read %s (%s) — starting with no registered items", self.path, exc)
                    self.path.rename(self.path.with_suffix(".broken.json"))
            self._rebuild()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "items": [vars(i) for i in self.items.values()]}), encoding="utf-8")
        os.replace(tmp, self.path)
        self._rebuild()

    def _rebuild(self) -> None:
        self._cache = {i.id: (np.asarray(i.embeddings, dtype=np.float32), np.asarray(i.hists, dtype=np.float32)) for i in self.items.values() if i.embeddings}
        self.version += 1

    # ------------------------------------------------------------------ registration
    def _features(self, crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if self.embedder is None:
            raise RuntimeError("item fingerprint model is not available")
        views = []
        for c in crops:  # augmentation: original + mirror + slightly tighter crop
            views.append(c)
            views.append(cv2.flip(c, 1))
            h, w = c.shape[:2]
            views.append(c[int(h * 0.06) : int(h * 0.94) or 1, int(w * 0.06) : int(w * 0.94) or 1])
        emb = self.embedder.embed(views)
        hists = np.stack([color_hist(c) for c in crops])
        return emb, hists

    def add(self, name: str, category: str, crops: list[np.ndarray], item_id: Optional[str] = None) -> MyItem:
        if not crops:
            raise ValueError("at least one photo of the item is needed")
        name = name.strip()[:48]
        if not name:
            raise ValueError("name is required")
        with self._lock:
            iid = item_id or slugify(name)
            if iid in self.items and item_id is None:
                raise ValueError(f"an item called '{name}' already exists — add views to it or choose another name")
            emb, hists = self._features(crops)
            self.photo_dir.mkdir(parents=True, exist_ok=True)
            photo = self.photo_dir / f"{iid}.jpg"
            cv2.imwrite(str(photo), cv2.resize(crops[0], (240, 240)) if min(crops[0].shape[:2]) > 0 else crops[0])
            item = MyItem(iid, name, category.strip().lower(), emb.tolist(), hists.tolist(), len(crops), time.strftime("%Y-%m-%dT%H:%M:%S"), str(photo.relative_to(self.path.parent)))
            self.items[iid] = item
            self._save()
            log.info("registered personal item '%s' (%s) from %d view(s)", name, category, len(crops))
            return item

    def add_views(self, item_id: str, crops: list[np.ndarray]) -> MyItem:
        with self._lock:
            item = self.items.get(item_id)
            if item is None:
                raise KeyError(item_id)
            emb, hists = self._features(crops)
            item.embeddings = (item.embeddings + emb.tolist())[-60:]
            item.hists = (item.hists + hists.tolist())[-20:]
            item.views += len(crops)
            self._save()
            return item

    def remove(self, item_id: str) -> bool:
        with self._lock:
            item = self.items.pop(item_id, None)
            if item is None:
                return False
            if item.photo:
                (self.path.parent / item.photo).unlink(missing_ok=True)
            self._save()
            return True

    def list(self) -> list[dict]:
        with self._lock:
            return [i.public() for i in self.items.values()]

    def categories(self) -> set[str]:
        with self._lock:
            return {i.category for i in self.items.values()}

    def photo_path(self, item_id: str) -> Optional[Path]:
        item = self.items.get(item_id)
        return (self.path.parent / item.photo) if item and item.photo else None

    # ------------------------------------------------------------------ recognition
    def scores(self, category: Optional[str], emb: np.ndarray, hist: np.ndarray) -> list[tuple[MyItem, float]]:
        """Similarity to registered items of `category` (None = items of every category)."""
        out = []
        with self._lock:
            for iid, (E, Hh) in self._cache.items():
                item = self.items[iid]
                if category is not None and item.category != category:
                    continue
                s_emb = float(np.max(E @ emb))
                s_hist = max((hist_similarity(hist, h) for h in Hh), default=0.0)
                out.append((item, W_EMB * s_emb + W_HIST * s_hist))
        out.sort(key=lambda x: -x[1])
        return out

    def match(self, category: Optional[str], emb: np.ndarray, hist: np.ndarray) -> Match:
        ranked = self.scores(category, emb, hist)
        if not ranked:
            return Match(None, 0.0, 0.0)
        best_item, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best - second
        if best >= self.threshold and (len(ranked) == 1 or margin >= self.margin):
            return Match(best_item, best, margin, second)
        return Match(None, best, margin, second)

    def identify(self, category: str, crops: list[np.ndarray]) -> list[Match]:
        if not crops or self.embedder is None or category not in self.categories():
            return [Match(None, 0.0, 0.0) for _ in crops]
        emb = self.embedder.embed(crops)
        return [self.match(category, e, color_hist(c)) for e, c in zip(emb, crops)]

    def identify_any(self, crops: list[np.ndarray]) -> list[Match]:
        """Compare against registered items of EVERY category. The detector's own category can be
        wrong (e.g. a wristwatch detected as 'keys'); a strong match to a registered watch fixes that."""
        if not crops or self.embedder is None or not self.items:
            return [Match(None, 0.0, 0.0) for _ in crops]
        emb = self.embedder.embed(crops)
        return [self.match(None, e, color_hist(c)) for e, c in zip(emb, crops)]


@dataclass
class TrackIdentity:
    """Votes over time so one blurry frame can't flip an item's identity."""

    votes: dict = field(default_factory=dict)  # item_id -> accumulated score
    checks: int = 0
    last_check: float = 0.0
    item_id: Optional[str] = None
    name: Optional[str] = None
    score: float = 0.0
    category: Optional[str] = None  # category of the recognised item (may differ from the detector's)

    def update(self, m: Match, now: float) -> None:
        self.checks += 1
        self.last_check = now
        if m.item is not None:
            self.votes[m.item.id] = self.votes.get(m.item.id, 0.0) + m.score
        else:
            self.votes["__unknown__"] = self.votes.get("__unknown__", 0.0) + 0.5
        best = max(self.votes.items(), key=lambda kv: kv[1])
        if best[0] != "__unknown__" and m.item is not None and best[0] == m.item.id:
            self.item_id, self.name, self.score, self.category = m.item.id, m.item.name, m.score, m.item.category
        elif best[0] == "__unknown__" and self.checks >= 3:
            self.item_id, self.name, self.score, self.category = None, None, 0.0, None


def build_registry(cfg, resolve) -> Optional[ItemRegistry]:
    """Create the registry (and the embedder) from the vision config. Never raises."""
    mc = cfg.my_items
    if not mc.enabled:
        return None
    embedder = None
    try:
        embedder = ItemEmbedder(resolve(mc.model_path))
    except Exception as exc:
        log.warning("personal item recognition disabled: %s", exc)
    return ItemRegistry(resolve(mc.registry_path), embedder, mc.threshold, mc.margin)
