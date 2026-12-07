"""Findora Vision command line.

    python -m findora_vision live    [--source 0 | http://PHONE-IP:8080/video | video.mp4] [--room "Bedroom"]
    python -m findora_vision serve   [--source 0] [--https] [--port 8002]
    python -m findora_vision detect  photo1.jpg photo2.jpg [--send]
    python -m findora_vision video   clip.mp4 [--send]
    python -m findora_vision enroll  --name "Car key" --category keys photo1.jpg photo2.jpg   (or --camera)
    python -m findora_vision items   [--remove car_key]
    python -m findora_vision zones   (draw "key hook", "shoe rack"... on the camera image)
    python -m findora_vision doctor
    python -m findora_vision bench
    python -m findora_vision build-model --size m        (optional, needs requirements-train.txt)
    python -m findora_vision train   --data my_dataset/data.yaml   (optional fine-tuning)
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import VisionConfig, resolve_path


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="path to a vision.yaml (default: config/vision.yaml)")
    p.add_argument("--model", default=None, help="ONNX model path (default from config)")
    p.add_argument("--room", "--camera-name", dest="room", default=None, help="room/camera name used in memories, e.g. 'Bedroom'")
    p.add_argument("--camera-id", default=None)
    p.add_argument("--memory-url", default=None, help="Findora Memory events URL (default http://127.0.0.1:8001/memory/events)")
    p.add_argument("--no-memory", action="store_true", help="do not send events to Findora Memory (local log only)")
    p.add_argument("--all-items", action="store_true", help="full-scene mode: remember items even if no hand touched them")
    p.add_argument("--hands", choices=["auto", "mediapipe", "detector", "none"], default=None)
    p.add_argument("--no-zoom", action="store_true", help="disable the hand-zoom refinement pass (faster)")
    p.add_argument("--wearable", action="store_true", help="first-person camera worn on the chest: only your own hands (entering from the bottom) count")
    p.add_argument("--cpu", action="store_true", help="do not use the graphics card (try this if nothing is detected on Windows)")
    p.add_argument("--debug-scores", action="store_true", help="start with the model-score overlay on (key D)")
    p.add_argument("-v", "--verbose", action="store_true")


def _apply(cfg: VisionConfig, a: argparse.Namespace) -> VisionConfig:
    if a.model:
        cfg.model.path = a.model
        cfg.model.labels = None
    if a.room:
        cfg.camera.camera_name = a.room
    if a.camera_id:
        cfg.camera.camera_id = a.camera_id
    if a.memory_url:
        cfg.memory.url = a.memory_url
    if a.no_memory:
        cfg.memory.enabled = False
    if a.all_items:
        cfg.interaction.hand_only = False
    if a.hands:
        cfg.hands.backend = a.hands
    if a.no_zoom:
        cfg.detection.hand_zoom = False
    if a.wearable:
        cfg.interaction.wearable = True
    if a.cpu:
        cfg.model.providers = "cpu"
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m findora_vision", description="Findora Vision — AI object & hand-interaction engine")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("live", help="live camera window (laptop webcam, phone over Wi-Fi, or a video file)")
    _common(p)
    p.add_argument("--source", default=None, help="0 = laptop webcam, 1 = second camera, http://PHONE-IP:8080/video, rtsp://..., or a video file")
    p.add_argument("--record", default=None, help="also save the annotated video to this .mp4")
    p.add_argument("--headless", action="store_true", help="no window (e.g. on a server)")

    p = sub.add_parser("serve", help="REST + WebSocket API and the live web console")
    _common(p)
    p.add_argument("--source", default=None, help="optional server-side camera for the MJPEG stream")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--https", action="store_true", help="serve over HTTPS (needed for phone browsers to use their camera)")

    p = sub.add_parser("detect", help="analyse photos and save annotated copies")
    _common(p)
    p.add_argument("images", nargs="+")
    p.add_argument("--out", default=None)
    p.add_argument("--send", action="store_true", help="store the found items in Findora Memory")
    p.add_argument("--hand-only", action="store_true")

    p = sub.add_parser("video", help="process a video file -> annotated MP4 + events JSON")
    _common(p)
    p.add_argument("path")
    p.add_argument("--out", default=None)
    p.add_argument("--send", action="store_true", help="send the events to Findora Memory")

    p = sub.add_parser("doctor", help="check that everything is installed correctly")
    _common(p)
    p.add_argument("--camera", action="store_true", help="also try to open the webcam")

    p = sub.add_parser("bench", help="measure model speed on this computer")
    _common(p)
    p.add_argument("--runs", type=int, default=20)

    p = sub.add_parser("enroll", help="register one of YOUR items (car key, house key, dad's wallet...)")
    _common(p)
    p.add_argument("--name", required=True, help='e.g. "Car key"')
    p.add_argument("--category", required=True, help="detector category: keys, wallet, phone, glasses, remote, earbuds, watch, bag")
    p.add_argument("photos", nargs="*", help="1-12 photos of the item (or use --camera)")
    p.add_argument("--camera", action="store_true", help="capture views live: hold the item in front of the camera")
    p.add_argument("--source", default=None)
    p.add_argument("--seconds", type=float, default=6.0)

    p = sub.add_parser("items", help="list (or remove) registered personal items")
    _common(p)
    p.add_argument("--remove", default=None, metavar="ITEM_ID")

    p = sub.add_parser("zones", help="draw named places (key hook, shoe rack...) on the camera image")
    _common(p)
    p.add_argument("--source", default=None)

    sub.add_parser("build-model", help="(optional) bake a new vocabulary into the ONNX model", add_help=False)
    sub.add_parser("build-embedder", help="(optional) re-export the item fingerprint model", add_help=False)
    sub.add_parser("train", help="(optional) fine-tune a detector on your own photos", add_help=False)

    args, rest = ap.parse_known_args(argv)
    if args.cmd == "build-model":
        from .tools.build_model import main as build_main

        return build_main(rest)
    if args.cmd == "train":
        from .tools.train import main as train_main

        return train_main(rest)
    if args.cmd == "build-embedder":
        from .tools.build_embedder import main as emb_main

        return emb_main(rest)
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if not args.cmd:
        ap.print_help()
        return 0

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = _apply(VisionConfig.load(args.config), args)

    if args.cmd == "live":
        from .live import run_live

        return run_live(cfg, args.source, show=not args.headless, record=args.record, debug=args.debug_scores)

    if args.cmd == "serve":
        import uvicorn

        from .api import create_app
        from .certs import ensure_self_signed, lan_ip

        host = args.host or cfg.server.host
        port = args.port or cfg.server.port
        app = create_app(cfg, source=args.source)
        scheme = "https" if args.https else "http"
        ssl = {}
        if args.https:
            cert, key = ensure_self_signed(resolve_path("data/certs"))
            ssl = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
        print("\n  Findora Vision is starting")
        print(f"  Console on this computer : {scheme}://localhost:{port}")
        print(f"  Console on your phone    : {scheme}://{lan_ip()}:{port}   (same Wi-Fi)")
        print(f"  API docs                 : {scheme}://localhost:{port}/docs\n")
        uvicorn.run(app, host=host, port=port, log_level="info", **ssl)
        return 0

    if args.cmd == "detect":
        from .live import detect_photos

        detect_photos(cfg, args.images, args.out, send=args.send, hand_only=args.hand_only)
        return 0

    if args.cmd == "video":
        from .live import process_video

        process_video(cfg, args.path, args.out, send=args.send)
        return 0

    if args.cmd in ("enroll", "items"):
        from .pipeline import build_detector
        from .reid import build_registry

        reg = build_registry(cfg, resolve_path)
        if reg is None or reg.embedder is None:
            print("Personal item recognition is not available (models/item_embedder.onnx missing or my_items.enabled is false).")
            return 1
        if args.cmd == "items":
            if args.remove:
                print("removed" if reg.remove(args.remove) else f"no item '{args.remove}'")
            items = reg.list()
            if not items:
                print("No personal items registered yet. Example:  python -m findora_vision enroll --name \"Car key\" --category keys --camera")
            for i in items:
                print(f"  {i['id']:<20} {i['name']:<20} category={i['category']:<8} views={i['views']}")
            return 0
        det = build_detector(cfg, "photo")
        category = args.category.strip().lower()
        if category not in det.labels_of_kind("target"):
            print(f"category must be one of: {', '.join(det.labels_of_kind('target'))}")
            return 2
        if args.camera:
            from .enroll import enroll_from_camera

            item = enroll_from_camera(cfg, reg, det, args.name, category, args.source, args.seconds)
        else:
            import cv2

            from .enroll import enroll_photos

            if not args.photos:
                print("give photos of the item, or use --camera")
                return 2
            try:
                item, accepted, rejected = enroll_photos(reg, det, args.name, category, [(ph, cv2.imread(ph)) for ph in args.photos])
            except ValueError as exc:
                print(f"Could not register: {exc}")
                return 1
            for r in rejected:
                print(f"  skipped {r['file']}: {r['reason']}")
        print(f"Registered '{item.name}' ({item.category}) from {item.views} view(s). It will now be recognised by name.")
        return 0

    if args.cmd == "zones":
        from .enroll import draw_zones

        draw_zones(cfg, args.source)
        return 0

    if args.cmd == "doctor":
        from .doctor import run_doctor

        return run_doctor(cfg, check_camera=args.camera)

    if args.cmd == "bench":
        from .doctor import run_bench

        return run_bench(cfg, args.runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
