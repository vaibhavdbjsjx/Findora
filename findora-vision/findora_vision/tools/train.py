"""(Optional) Fine-tune a closed-set YOLO26 detector on your own photos.

The shipped open-vocabulary model already finds keys and wallets with no
training. For the very best accuracy on *your* keys and *your* wallet you can
fine-tune: take ~150-300 photos, label them (Roboflow or CVAT, export "YOLO"
format) with classes such as keys, wallet, hand, then:

    pip install -r requirements-train.txt
    python -m findora_vision train --data path/to/data.yaml --epochs 60 --size s

The result is exported to models/findora-custom.onnx (+ .json) and can be used
right away:  python -m findora_vision live --model models/findora-custom.onnx
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KINDS = {"hand": "hand", "face": "face", "table": "anchor", "desk": "anchor", "sofa": "anchor", "bed": "anchor", "shelf": "anchor"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset YAML in Ultralytics/YOLO format")
    ap.add_argument("--size", default="s", choices=list("nsmlx"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="'0' for the first NVIDIA GPU, 'cpu', or 'mps' (Apple)")
    ap.add_argument("--name", default="findora-custom")
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed. Run:  pip install -r requirements-train.txt", file=sys.stderr)
        return 2

    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    names = data["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)

    model = YOLO(f"yolo26{args.size}.pt")
    t0 = time.time()
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device, name=args.name, patience=20, cos_lr=True, close_mosaic=10)
    metrics = model.val()
    best = Path(model.trainer.best)
    print(f"[train] best weights: {best}  (mAP50-95={getattr(metrics.box, 'map', float('nan')):.3f})")
    trained = YOLO(str(best))
    exported = Path(trained.export(format="onnx", imgsz=args.imgsz, simplify=True))
    out_dir = ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    onnx_path = out_dir / f"{args.name}.onnx"
    shutil.copy(exported, onnx_path)
    meta = {
        "name": args.name,
        "base_model": f"yolo26{args.size}.pt (fine-tuned)",
        "imgsz": args.imgsz,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "classes": [
            {"index": i, "label": n.lower(), "kind": DEFAULT_KINDS.get(n.lower(), "target"), "display": n.title(), "conf": 0.35, "prompts": [n]}
            for i, n in enumerate(names)
        ],
    }
    (out_dir / f"{args.name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[train] done in {(time.time() - t0) / 60:.1f} min -> {onnx_path}")
    print(f"        use it:  python -m findora_vision live --model models/{args.name}.onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
