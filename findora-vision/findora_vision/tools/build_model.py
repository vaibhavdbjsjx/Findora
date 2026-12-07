"""Bake the FindoraAI vocabulary into a YOLOE-26 model and export it to ONNX.

Why: YOLOE is an *open-vocabulary* detector — it can find "keys" or "wallet"
(classes that normal COCO-trained YOLO models do not have) from text prompts.
Computing those text embeddings needs a 240 MB CLIP text encoder + PyTorch.
We do that ONCE here, fuse the embeddings into the detection head and export a
plain ONNX file, so the runtime only needs onnxruntime + OpenCV (fast, small,
works on any laptop CPU).

Usage (needs: pip install -r requirements-train.txt):
    python -m findora_vision build-model --size s
    python -m findora_vision build-model --size m --vocab config/vocabulary.yaml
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


def load_vocab(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = data.get("classes") or []
    seen = set()
    for c in classes:
        for key in ("label", "kind", "prompts"):
            if key not in c:
                raise ValueError(f"vocabulary entry {c} is missing '{key}'")
        if c["label"] in seen:
            raise ValueError(f"duplicate label '{c['label']}' in vocabulary")
        if c["kind"] not in {"target", "hand", "face", "anchor"}:
            raise ValueError(f"bad kind '{c['kind']}' for {c['label']}")
        seen.add(c["label"])
    return classes


def ensembled_embeddings(model, classes: list[dict]):
    """Average the normalised CLIP text features of every prompt of a class."""
    import torch

    feats = []
    for c in classes:
        f = model.model.get_text_pe(list(c["prompts"]), without_reprta=True).detach().clone()[0]
        f = f / f.norm(dim=-1, keepdim=True)
        e = f.mean(0)
        feats.append(e / e.norm())
    stacked = torch.stack(feats)[None].detach().clone()
    head = model.model.model[-1]
    with torch.inference_mode():
        tpe = head.get_tpe(stacked)
    return tpe.detach().clone()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="s", choices=list("nsmlx"), help="YOLOE-26 model size (s = real-time on CPU, m = more accurate)")
    ap.add_argument("--weights", default=None, help="path to yoloe-26?-seg.pt (downloaded automatically if omitted)")
    ap.add_argument("--vocab", default=str(ROOT / "config" / "vocabulary.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "models"))
    args = ap.parse_args(argv)

    try:
        from ultralytics import YOLOE
    except ImportError:
        print("ultralytics is not installed. Run:  pip install -r requirements-train.txt", file=sys.stderr)
        return 2

    classes = load_vocab(Path(args.vocab))
    weights = args.weights or f"yoloe-26{args.size}-seg.pt"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"findora-yoloe26{args.size}"

    t0 = time.time()
    print(f"[build] loading {weights}")
    model = YOLOE(weights)
    print(f"[build] encoding {sum(len(c['prompts']) for c in classes)} prompts for {len(classes)} classes")
    tpe = ensembled_embeddings(model, classes)
    model.set_classes([c["label"] for c in classes], tpe)
    print("[build] exporting ONNX ...")
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False, verbose=False))
    onnx_path = out_dir / f"{name}.onnx"
    shutil.move(str(exported), onnx_path)

    meta = {
        "name": name,
        "base_model": Path(weights).name,
        "imgsz": args.imgsz,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "classes": [
            {
                "index": i,
                "label": c["label"],
                "kind": c["kind"],
                "display": c.get("display", c["label"]),
                "icon": c.get("icon", ""),
                "conf": float(c.get("conf", 0.3)),
                "prompts": list(c["prompts"]),
            }
            for i, c in enumerate(classes)
        ],
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build] done in {time.time() - t0:.1f}s -> {onnx_path} (+ {name}.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
