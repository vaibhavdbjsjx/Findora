"""Environment check (`python -m findora_vision doctor`) and speed benchmark (`bench`)."""

from __future__ import annotations

import importlib
import platform
import sys
import time

import numpy as np

from .config import VisionConfig, resolve_path

OK, WARN, FAIL = "\033[92mOK  \033[0m", "\033[93mWARN\033[0m", "\033[91mFAIL\033[0m"
if platform.system() == "Windows":  # plain text on old Windows consoles
    OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def _line(status: str, what: str, detail: str = "") -> None:
    print(f"  [{status}] {what:<30} {detail}")


def run_doctor(cfg: VisionConfig, check_camera: bool = False) -> int:
    print("\nFindora Vision — environment check\n")
    failures = 0
    v = sys.version_info
    if (3, 10) <= (v.major, v.minor) <= (3, 13):
        _line(OK, "Python", platform.python_version())
    else:
        _line(WARN, "Python", f"{platform.python_version()} (tested on 3.11 / 3.12)")
    for mod, name, required in (
        ("numpy", "numpy", True),
        ("cv2", "opencv", True),
        ("onnxruntime", "onnxruntime", True),
        ("fastapi", "fastapi", True),
        ("uvicorn", "uvicorn", True),
        ("httpx", "httpx", True),
        ("yaml", "PyYAML", True),
        ("mediapipe", "mediapipe (hand landmarks)", False),
        ("cryptography", "cryptography (HTTPS mode)", False),
    ):
        try:
            m = importlib.import_module(mod)
            _line(OK, name, getattr(m, "__version__", ""))
        except Exception as exc:
            if required:
                failures += 1
                _line(FAIL, name, f"not installed ({exc.__class__.__name__}) -> pip install -r requirements.txt")
            else:
                _line(WARN, name, "not installed (optional)")

    models = [cfg.model.large, cfg.model.medium] if cfg.model.path == "auto" else [cfg.model.path]
    found = 0
    for m in models:
        model = resolve_path(m)
        if model.exists():
            found += 1
            _line(OK, "detector model", f"{model.name} ({model.stat().st_size / 1e6:.0f} MB)")
        else:
            _line(WARN, "detector model", f"missing: {model}")
    if not found:
        failures += 1
        _line(FAIL, "detector model", "no model file found in models/")
    try:
        import onnxruntime as ort

        prov = [p for p in ort.get_available_providers() if p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider")]
        _line(OK if prov else WARN, "hardware acceleration", ", ".join(prov) if prov else "none (CPU only) — on Windows: pip install onnxruntime-directml")
    except Exception:
        pass
    hand_model = resolve_path(cfg.hands.model_path)
    _line(OK if hand_model.exists() else WARN, "hand landmark model", hand_model.name if hand_model.exists() else "missing (detector hands will be used)")
    emb = resolve_path(cfg.my_items.model_path)
    if emb.exists():
        from .reid import build_registry

        reg = build_registry(cfg, resolve_path)
        n = len(reg.items) if reg else 0
        names = ", ".join(i.name for i in reg.items.values()) if reg and n else "none yet — python -m findora_vision enroll ..."
        _line(OK, "personal items (My Items)", f"{emb.name} · {n} registered: {names}")
    else:
        _line(WARN, "personal items (My Items)", "item_embedder.onnx missing — car key vs house key recognition disabled")
    if cfg.camera.zones:
        _line(OK, "named zones", ", ".join(z.name for z in cfg.camera.zones))

    if not failures:
        try:
            from .pipeline import FindoraPipeline

            p = FindoraPipeline(cfg)
            img = np.full((720, 1280, 3), 127, dtype=np.uint8)
            t = time.perf_counter()
            p.process(img, emit=False)
            _line(OK, "pipeline smoke test", f"live model={p.detector.model_path.name} | {(time.perf_counter() - t) * 1000:.0f} ms/frame | hands={p.hand_backend} | {p.detector.providers[0]}")
            p.close()
        except Exception as exc:
            failures += 1
            _line(FAIL, "pipeline smoke test", str(exc))

    if cfg.memory.enabled:
        try:
            import httpx

            base = cfg.memory.url.rsplit("/events", 1)[0]
            r = httpx.get(base + "/health", timeout=2.0)
            _line(OK if r.status_code == 200 else WARN, "Findora Memory server", f"{base} -> HTTP {r.status_code}")
        except Exception:
            _line(WARN, "Findora Memory server", f"not reachable at {cfg.memory.url} (start it, or events stay in the local log)")

    if check_camera:
        import cv2

        cap = cv2.VideoCapture(0)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        _line(OK if ok else FAIL, "webcam 0", f"{frame.shape[1]}x{frame.shape[0]}" if ok else "could not read a frame")
        failures += 0 if ok else 1

    print("\n  " + ("All good — run:  python -m findora_vision live" if not failures else f"{failures} problem(s) found — see above") + "\n")
    return 1 if failures else 0


def run_bench(cfg: VisionConfig, runs: int = 20) -> int:
    from .detector import Detector

    paths = [cfg.model.large, cfg.model.medium] if cfg.model.path == "auto" else [cfg.model.path]
    img = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
    for p in paths:
        path = resolve_path(p)
        if not path.exists():
            continue
        d = Detector(path, threads=cfg.model.threads, providers=cfg.model.providers)
        d.detect(img)  # warm-up
        times = []
        for _ in range(runs):
            t = time.perf_counter()
            d.detect(img)
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        med = times[len(times) // 2]
        print(f"{d.model_path.name:28} median {med:7.1f} ms  (~{1000 / med:4.1f} frames/s)  on {d.providers[0]}")
    print(f"Live mode uses the Large model when it is under {cfg.model.max_live_ms:.0f} ms, otherwise Medium.")
    return 0
