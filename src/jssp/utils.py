"""Small shared helpers: devices, seeding, where results go."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DRIVE_RESULTS = Path("/content/drive/MyDrive/jssp-gnn-rl/results")


def on_colab() -> bool:
    return "google.colab" in sys.modules or Path("/content").is_dir()


def results_root() -> Path:
    """Google Drive on Colab (if mounted), so runs survive the runtime; else results/ in the repo."""
    if on_colab() and DRIVE_RESULTS.parent.parent.is_dir():
        return DRIVE_RESULTS
    return ROOT / "results"


def pick_device(name: str = "auto"):
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
