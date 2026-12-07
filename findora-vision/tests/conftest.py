import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from findora_vision.config import VisionConfig  # noqa: E402

SAMPLES = ROOT / "samples"


@pytest.fixture()
def cfg(tmp_path):
    c = VisionConfig.load()
    c.memory.enabled = False
    c.memory.jsonl_path = str(tmp_path / "events.jsonl")
    return c


def has_models() -> bool:
    return (ROOT / "models" / "findora-yoloe26m.onnx").exists() or (ROOT / "models" / "findora-yoloe26l.onnx").exists()
