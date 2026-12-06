"""Seeding, metric export and miscellaneous helpers."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config


def set_seed(seed: int = config.SEED, threads: int = config.NUM_THREADS) -> None:
    """Seed Python, NumPy and PyTorch and request deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(threads)


def out_path(*parts) -> Path:
    p = config.OUTPUT_DIR.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, *parts) -> Path:
    p = out_path(*parts)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)
    return p


def load_json(*parts):
    with open(config.OUTPUT_DIR.joinpath(*parts)) as f:
        return json.load(f)


def save_csv(rows, *parts) -> Path:
    p = out_path(*parts)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(p, index=False)
    return p


def environment_info() -> dict:
    import platform
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "threads": torch.get_num_threads(), "platform": platform.platform()}
