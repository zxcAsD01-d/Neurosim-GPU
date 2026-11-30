"""Machine-independent paths for the historical training recipes."""
from __future__ import annotations

import os
from pathlib import Path

WORK_DIR = Path(os.environ.get("NEUROLM_WORK_DIR", "runs/neurolm")).expanduser()
PRIVATE_DATA_DIR = Path(os.environ.get("NEUROLM_PRIVATE_DATA_DIR", "data/private")).expanduser()
WEIGHTS_DIR = Path(os.environ.get("NEUROLM_WEIGHTS_DIR", "weights")).expanduser()
TOKENIZER_PATH = Path(os.environ.get(
    "NEUROLM_TOKENIZER", str(Path(__file__).parent / "assets/tokenizer_16k.json")
)).expanduser()


def checkpoint_source(default: Path) -> Path:
    return Path(os.environ.get("NEUROLM_SOURCE_CHECKPOINT", str(default))).expanduser()
