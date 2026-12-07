"""Desktop live mode (OpenCV window) and offline video / photo processing."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import cv2

from .api import build_sink, hud_info, preview_frame
from .config import VisionConfig, parse_source, resolve_path
from .draw import render
from .pipeline import FindoraPipeline
from .sources import VideoSource

log = logging.getLogger("findora.live")

HELP = "keys:  Q/Esc quit   H hand-focus on/off   W wearable on/off   D show model scores   A furniture boxes   S snapshot   Space pause"


def _print_event(ev) -> None:
    t = ev.timestamp.astimezone().strftime("%H:%M:%S")
    print(f"  [{t}] {ev.event_type.upper():<12} {ev.display_name or ev.label:<10} {ev.location.description:<28} conf={ev.confidence:.2f}")


def run_live(cfg: VisionConfig, source=None, show: bool = True, max_frames: Optional[int] = None, record: Optional[str] = None, debug: bool = False) -> int:
    src = parse_source(source if source is not None else cfg.camera.source)
    sink = build_sink(cfg)
    pipeline = FindoraPipeline(cfg, sink=sink)
    print(f"Findora Vision | model={pipeline.detector.model_path.name} | hands={pipeline.hand_backend} | source={src!r}")
    print(f"Memory: {'-> ' + cfg.memory.url if cfg.memory.enabled else 'disabled'}  (+ local log {cfg.memory.jsonl_path})")
    if show:
        print(HELP)
    writer = None
    show_anchors, paused, frames = True, False, 0
    snap_dir = resolve_path("data/screenshots")
    try:
        with VideoSource(src, cfg.camera.width, cfg.camera.height, cfg.camera.flip, cfg.camera.rotate) as cam:
            t_start = time.time()
            img = None
            while True:
                if not paused:
                    ok, frame, ts = cam.read(timeout=10.0)
                    if not ok:
                        if cam.is_file:
                            print("End of video.")
                            break
                        print("No frame from camera for 10 s — check the source.")
                        continue
                    if cam.is_file:
                        ts = t_start + ts
                    result = pipeline.process(frame, ts)
                    for ev in result.events:
                        _print_event(ev)
                    shown = preview_frame(pipeline, frame, result)
                    img = render(shown, result, hud_info(pipeline, result, sink), pipeline.recent_events, show_anchors=show_anchors, candidates=pipeline.candidates if debug else None)
                    if record:
                        if writer is None:
                            Path(record).parent.mkdir(parents=True, exist_ok=True)
                            fps = cam.file_fps if cam.is_file else 15.0
                            writer = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
                        writer.write(img)
                    frames += 1
                    if max_frames and frames >= max_frames:
                        break
                if show and img is not None:
                    cv2.imshow("Findora Vision", img)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("h"):
                        pipeline.set_hand_only(not pipeline.hand_only)
                        print(f"hand focus: {'ON' if pipeline.hand_only else 'OFF'}")
                    elif key == ord("a"):
                        show_anchors = not show_anchors
                    elif key == ord("d"):
                        debug = not debug
                        print(f"model scores overlay: {'ON' if debug else 'OFF'}")
                    elif key == ord("w"):
                        pipeline.cfg.interaction.wearable = not pipeline.cfg.interaction.wearable
                        print(f"wearable (first-person) mode: {'ON' if pipeline.cfg.interaction.wearable else 'OFF'}")
                    elif key == ord("s"):
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        p = snap_dir / f"findora_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                        cv2.imwrite(str(p), img)
                        print(f"saved {p}")
                    elif key == ord(" "):
                        paused = not paused
                    try:
                        if cv2.getWindowProperty("Findora Vision", cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        pipeline.close()
        sink.close(timeout=5.0)
    return 0


def process_video(cfg: VisionConfig, path: str, out: Optional[str] = None, send: bool = False) -> dict:
    """Run the full pipeline over a video file; writes an annotated MP4 and an events JSON file."""
    if not send:
        cfg.memory.enabled = False
    sink = build_sink(cfg)
    pipeline = FindoraPipeline(cfg, sink=sink)
    out = out or str(resolve_path("data/output") / (Path(path).stem + "_findora.mp4"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    writer, events, frames = None, [], 0
    t0 = time.time()
    try:
        with VideoSource(path) as cam:
            start = time.time()
            while True:
                ok, frame, ts = cam.read()
                if not ok:
                    break
                result = pipeline.process(frame, start + ts)
                for ev in result.events:
                    _print_event(ev)
                    d = ev.model_dump(mode="json")
                    d.pop("snapshot_jpeg_b64", None)
                    d.pop("crop_jpeg_b64", None)
                    events.append(d)
                img = render(preview_frame(pipeline, frame, result), result, hud_info(pipeline, result, sink), pipeline.recent_events)
                if writer is None:
                    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), cam.file_fps or 25.0, (img.shape[1], img.shape[0]))
                writer.write(img)
                frames += 1
                if frames % 50 == 0:
                    print(f"  ... {frames}/{cam.frame_count or '?'} frames")
    finally:
        if writer is not None:
            writer.release()
        pipeline.close()
        sink.close(timeout=10.0)
    ev_path = Path(out).with_suffix(".events.json")
    ev_path.write_text(json.dumps(events, indent=2), encoding="utf-8")
    summary = {"frames": frames, "events": len(events), "seconds": round(time.time() - t0, 1), "video": out, "events_file": str(ev_path)}
    print(json.dumps(summary, indent=2))
    return summary


def detect_photos(cfg: VisionConfig, paths: list[str], out_dir: Optional[str] = None, send: bool = False, hand_only: bool = False) -> list[dict]:
    from .pipeline import build_detector

    if not send:
        cfg.memory.enabled = False
    sink = build_sink(cfg) if send else None
    pipeline = FindoraPipeline(cfg, detector=build_detector(cfg, "photo"), sink=sink)
    out_dir_p = Path(out_dir) if out_dir else resolve_path("data/output")
    out_dir_p.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                print(f"!! cannot read {p}")
                continue
            res = pipeline.detect_image(img, emit=send, hand_only=hand_only)
            annotated = render(preview_frame(pipeline, img, res), res, None, ())
            dst = out_dir_p / (Path(p).stem + "_findora.jpg")
            cv2.imwrite(str(dst), annotated)
            items = [f"{i.display} {i.confidence:.2f}{' (in hand)' if i.near_hand else ''}" for i in res.items]
            print(f"{Path(p).name}: {len(res.items)} item(s) {items} | hands={len(res.hands)} | {res.inference_ms:.0f} ms -> {dst}")
            d = res.to_dict()
            d["file"] = p
            d["annotated"] = str(dst)
            results.append(d)
    finally:
        pipeline.close()
        if sink is not None:
            sink.close(timeout=10.0)
    return results
