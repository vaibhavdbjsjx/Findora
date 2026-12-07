"""Export the item-fingerprint model (Meta DINOv2 ViT-S/14) to a small int8 ONNX file.

DINOv2 is a self-supervised vision transformer whose features are excellent at
telling *individual objects* apart (your car key vs your house key), which a
category detector cannot do. The runtime only needs onnxruntime.

    pip install -r requirements-train.txt transformers safetensors
    python -m findora_vision build-embedder
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "models" / "item_embedder.onnx"))
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args(argv)
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed. Run:  pip install -r requirements-train.txt", file=sys.stderr)
        return 2

    t0 = time.time()
    try:
        from transformers import Dinov2Model
    except ImportError:
        print("transformers is not installed. Run:  pip install transformers safetensors", file=sys.stderr)
        return 2
    # Weights are plain safetensors data (no remote code is executed).
    model = Dinov2Model.from_pretrained("facebook/dinov2-small", use_safetensors=True).eval()

    class Embed(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            h = self.m(pixel_values=x).last_hidden_state  # (B, 1 + patches, 384), layer-normed
            return torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)  # (B, 768): CLS + mean patch

    wrapper = Embed(model).eval()
    dummy = torch.randn(2, 3, 224, 224)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fp32 = out.with_name(out.stem + "_fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(
            wrapper, dummy, str(fp32), input_names=["images"], output_names=["embedding"],
            dynamic_axes={"images": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False,
        )
    if args.no_quantize:
        shutil.move(fp32, out)
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32), str(out), weight_type=QuantType.QInt8)
        fp32.unlink(missing_ok=True)
    print(f"[embedder] {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
