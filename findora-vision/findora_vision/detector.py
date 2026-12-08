"""Open-vocabulary object detector running on ONNX Runtime.

The model is YOLOE-26 (Ultralytics, 2026 generation of YOLO) with the FindoraAI
vocabulary baked in (see tools/build_model.py). Running it through ONNX Runtime
means no PyTorch is needed at runtime and inference is fast on a laptop CPU.

The decoder supports both ONNX layouts Ultralytics can produce:
  * raw:      (1, 4 + num_classes [+ mask coeffs], N)   -> we run NMS
  * end2end:  (1, N, 6 [+ mask coeffs])                 -> already NMS-free
so custom fine-tuned YOLO models (tools/train.py) work with the same code.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger("findora.detector")

KINDS = ("target", "hand", "face", "anchor")


@dataclass
class ClassInfo:
    index: int
    label: str
    kind: str = "target"
    display: str = ""
    icon: str = ""
    conf: float = 0.25


@dataclass
class Detection:
    label: str
    kind: str
    confidence: float
    box: list[float]  # x1, y1, x2, y2 in original frame pixels
    class_index: int = -1
    display: str = ""

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "kind": self.kind,
            "display": self.display or self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 1) for v in self.box],
        }


@dataclass
class LetterboxInfo:
    scale: float
    pad_x: float
    pad_y: float
    width: int
    height: int


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize keeping aspect ratio and pad to size x size (grey 114), like Ultralytics."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else image
    pad_x = (size - nw) / 2.0
    pad_y = (size - nh) / 2.0
    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if out.shape[0] != size or out.shape[1] != size:  # rounding guard
        out = cv2.resize(out, (size, size))
    return out, LetterboxInfo(scale, float(left), float(top), w, h)


def unletterbox(boxes: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Map (N,4) xyxy boxes from model space back to the original image."""
    if boxes.size == 0:
        return boxes
    b = boxes.copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - info.pad_x) / info.scale
    b[:, [1, 3]] = (b[:, [1, 3]] - info.pad_y) / info.scale
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, info.width)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, info.height)
    return b


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float, max_det: int) -> np.ndarray:
    """Class-aware NMS using OpenCV (offset trick so classes never suppress each other)."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    offset = classes.astype(np.float32)[:, None] * 4096.0
    b = boxes + offset
    xywh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.astype(float).tolist(), 0.0, float(iou), top_k=max_det)
    if idx is None or len(idx) == 0:
        return np.zeros((0,), dtype=np.int64)
    return np.asarray(idx, dtype=np.int64).reshape(-1)[:max_det]


def decode_raw(out: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(1, 4+nc+nm, N) -> boxes xyxy (N,4), best score (N,), best class (N,)."""
    pred = out[0]
    if pred.shape[0] < 4 + num_classes and pred.shape[1] >= 4 + num_classes:
        pred = pred.T  # tolerate (N, C) layouts
    pred = pred.T  # -> (N, C)
    cxcywh = pred[:, :4]
    cls_scores = pred[:, 4 : 4 + num_classes]
    cls = cls_scores.argmax(axis=1)
    score = cls_scores[np.arange(len(cls)), cls]
    boxes = np.empty_like(cxcywh)
    boxes[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2
    boxes[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2
    boxes[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2
    boxes[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2
    return boxes, score, cls


def decode_end2end(out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(1, N, 6+nm) -> boxes xyxy, score, class."""
    pred = out[0]
    return pred[:, :4].copy(), pred[:, 4].copy(), pred[:, 5].astype(np.int64)


def suppress_cross_class(
    dets: list["Detection"],
    iou_thr: float = 0.65,
    priority_labels: Optional[set[str]] = None,
) -> list["Detection"]:
    """One physical item = one label: drop a personal-item box that heavily overlaps a stronger
    personal-item box of another class (e.g. 'glasses' and 'keys' on the same bracelet).
    When `priority_labels` (look_for) is set, active labels are evaluated first so an ignored
    class (like 'glasses' or 'remote') never suppresses an active class like 'keys'."""
    from .geometry import iou as _iou

    ordered = sorted(
        dets,
        key=lambda d: (0 if (not priority_labels or d.kind != "target" or d.label in priority_labels) else 1, -d.confidence),
    )
    kept: list[Detection] = []
    for d in ordered:
        if d.kind == "target" and any(k.kind == "target" and k.label != d.label and _iou(k.box, d.box) >= iou_thr for k in kept):
            continue
        kept.append(d)
    return kept


def load_class_info(labels_path: Path) -> tuple[list[ClassInfo], dict]:
    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    infos = []
    for c in meta["classes"]:
        kind = c.get("kind", "target")
        if kind not in KINDS:
            kind = "target"
        infos.append(
            ClassInfo(
                index=int(c["index"]),
                label=str(c["label"]),
                kind=kind,
                display=c.get("display", c["label"]),
                icon=c.get("icon", ""),
                conf=float(c.get("conf", 0.25)),
            )
        )
    infos.sort(key=lambda x: x.index)
    return infos, meta


class Detector:
    """Thread-safe ONNX detector. Create once, share everywhere."""

    def __init__(
        self,
        model_path: str | Path,
        labels_path: str | Path | None = None,
        conf: float = 0.25,
        iou: float = 0.5,
        class_conf: Optional[dict[str, float]] = None,
        max_detections: int = 100,
        threads: int = 0,
        providers: str = "auto",
        priority_labels: Optional[set[str]] = None,
    ):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}\n"
                "The ONNX model ships inside the zip under models/. If you deleted it, rebuild it with\n"
                "    python -m findora_vision build-model --size s"
            )
        labels_path = Path(labels_path) if labels_path else self.model_path.with_suffix(".json")
        if not labels_path.exists():
            raise FileNotFoundError(f"Labels file not found: {labels_path}")
        self.classes, self.meta = load_class_info(labels_path)
        if not self.classes:
            raise ValueError(f"Labels file has no classes: {labels_path}")
        self.num_classes = len(self.classes)
        self.iou = iou
        self.max_detections = max_detections
        self.priority_labels = set(priority_labels) if priority_labels else None
        # Per-class thresholds: vocabulary default < global floor override < explicit per-class override
        overrides = class_conf or {}
        self.thresholds = np.array(
            [float(overrides.get(c.label, c.conf if c.conf else conf)) for c in self.classes], dtype=np.float32
        )
        self.min_threshold = float(self.thresholds.min()) if len(self.thresholds) else conf

        self.session = self._create_session(ort, threads, providers)
        self.providers = self.session.get_providers()
        self.accelerated = self.providers[0] != "CPUExecutionProvider"
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.imgsz = int(shape[2]) if isinstance(shape[2], int) else int(self.meta.get("imgsz", 640))
        out0 = self.session.get_outputs()[0]
        self.output_name = out0.name
        out_shape = out0.shape
        if len(out_shape) == 3 and isinstance(out_shape[1], int) and isinstance(out_shape[2], int):
            if out_shape[2] > out_shape[1] and out_shape[1] < 4 + self.num_classes:
                raise ValueError(
                    f"Model {self.model_path.name} output shape {out_shape} is incompatible with "
                    f"{self.num_classes} classes in {labels_path.name}"
                )
        self._lock = threading.Lock()
        self.last_inference_ms = 0.0
        self.last_candidates: list[Detection] = []
        target_summary = ", ".join(f"{c.index}:{c.label}" for c in self.classes if c.kind == "target")
        log.info(
            "Detector ready: %s (%d classes, imgsz=%d, providers=%s, targets=[%s])",
            self.model_path.resolve(),
            self.num_classes,
            self.imgsz,
            self.providers,
            target_summary,
        )

    # ------------------------------------------------------------------
    def _create_session(self, ort, threads: int, providers: str):
        """Pick the fastest available hardware: NVIDIA CUDA > DirectML (any Windows GPU) > Apple CoreML > CPU.

        If an accelerator fails to initialise we silently fall back to the CPU.
        """
        available = ort.get_available_providers()
        candidates: list = []
        if providers == "auto":
            if "CUDAExecutionProvider" in available:
                candidates.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
            if "DmlExecutionProvider" in available:
                candidates.append(["DmlExecutionProvider", "CPUExecutionProvider"])
            if "CoreMLExecutionProvider" in available:
                cache = self.model_path.parent.parent / "data" / "coreml-cache"
                try:
                    cache.mkdir(parents=True, exist_ok=True)
                    opts = {"ModelFormat": "NeuralNetwork", "MLComputeUnits": "ALL", "ModelCacheDirectory": str(cache)}
                except OSError:
                    opts = {"ModelFormat": "NeuralNetwork", "MLComputeUnits": "ALL"}
                candidates.append([("CoreMLExecutionProvider", opts), "CPUExecutionProvider"])
        candidates.append(["CPUExecutionProvider"])

        last_exc: Optional[Exception] = None
        for prov in candidates:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3  # only errors
            if threads and threads > 0:
                so.intra_op_num_threads = threads
            first = prov[0] if isinstance(prov[0], str) else prov[0][0]
            if first == "DmlExecutionProvider":  # DirectML requirements
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            try:
                sess = ort.InferenceSession(str(self.model_path), sess_options=so, providers=prov)
                if first != "CPUExecutionProvider":
                    log.info("Using hardware acceleration: %s", first)
                return sess
            except Exception as exc:  # pragma: no cover - hardware dependent
                last_exc = exc
                log.warning("%s unavailable (%s) — trying the next option", first, str(exc).splitlines()[0][:160])
        raise RuntimeError(f"could not create an ONNX Runtime session: {last_exc}")

    def benchmark(self, runs: int = 3) -> float:
        """Median inference time in ms on a dummy frame (also warms up the session)."""
        img = np.full((720, 1280, 3), 114, dtype=np.uint8)
        self.detect(img)
        times = []
        for _ in range(runs):
            self.detect(img)
            times.append(self.last_inference_ms)
        times.sort()
        return times[len(times) // 2]

    def info(self) -> dict:
        return {
            "model": self.model_path.name,
            "base_model": self.meta.get("base_model"),
            "imgsz": self.imgsz,
            "providers": self.providers,
            "classes": [
                {"label": c.label, "kind": c.kind, "display": c.display, "icon": c.icon, "threshold": float(t)}
                for c, t in zip(self.classes, self.thresholds)
            ],
        }

    def labels_of_kind(self, kind: str) -> list[str]:
        return [c.label for c in self.classes if c.kind == kind]

    def class_by_label(self, label: str) -> Optional[ClassInfo]:
        return next((c for c in self.classes if c.label == label), None)

    # ------------------------------------------------------------------
    def preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]:
        if frame_bgr is None or frame_bgr.ndim != 3:
            raise ValueError("expected a BGR image with shape (H, W, 3)")
        img, info = letterbox(frame_bgr, self.imgsz)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        return blob, info

    def postprocess(self, out: np.ndarray, info: LetterboxInfo) -> list[Detection]:
        if out.ndim != 3:
            raise ValueError(f"unexpected model output shape {out.shape}")
        is_raw = out.shape[1] >= 4 + self.num_classes and out.shape[2] > out.shape[1]
        if is_raw:
            boxes, scores, cls = decode_raw(out, self.num_classes)
        else:
            boxes, scores, cls = decode_end2end(out)
        cls = cls.clip(0, self.num_classes - 1)
        self._remember_candidates(boxes, scores, cls, info)
        keep = scores >= self.thresholds[cls]
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        if is_raw and len(boxes):
            idx = nms_per_class(boxes, scores, cls, self.iou, self.max_detections)
            boxes, scores, cls = boxes[idx], scores[idx], cls[idx]
        boxes = unletterbox(boxes, info)
        dets = []
        for b, s, c in zip(boxes, scores, cls):
            if b[2] - b[0] < 2 or b[3] - b[1] < 2:
                continue
            ci = self.classes[int(c)]
            dets.append(Detection(ci.label, ci.kind, float(s), [float(v) for v in b], ci.index, ci.display))
        dets.sort(key=lambda d: -d.confidence)
        return suppress_cross_class(dets, priority_labels=getattr(self, "priority_labels", None))[: self.max_detections]

    def _remember_candidates(self, boxes, scores, cls, info) -> None:
        """Keep the strongest personal-item candidates, even below threshold (debug score overlay)."""
        if not hasattr(self, "_target_mask"):
            self._target_mask = np.array([c.kind == "target" for c in self.classes])
        m = (scores >= 0.08) & self._target_mask[cls]
        if not m.any():
            self.last_candidates = []
            return
        b, s, c = boxes[m], scores[m], cls[m]
        order = np.argsort(-s)[:40]
        b, s, c = b[order], s[order], c[order]
        idx = nms_per_class(b, s, c, 0.5, 6) if len(b) and b.shape[1] == 4 and (b[:, 2] > b[:, 0]).all() else np.arange(min(6, len(b)))
        bb = unletterbox(b[idx].copy(), info)
        self.last_candidates = [Detection(self.classes[int(k)].label, "target", float(v), [float(x) for x in box], int(k), self.classes[int(k)].display) for box, v, k in zip(bb, s[idx], c[idx])]

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        blob, info = self.preprocess(frame_bgr)
        t0 = time.perf_counter()
        with self._lock:
            out = self.session.run([self.output_name], {self.input_name: blob})[0]
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        return self.postprocess(out, info)


def default_threads() -> int:
    n = os.cpu_count() or 4
    return max(1, min(8, n - 1))
