"""Reproducibility, device detection, and runtime environment reporting."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed all random number generators used across the pipeline."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device when requested and available, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_amp(use_amp: bool, device: torch.device) -> bool:
    """Enable automatic mixed precision only when requested and running on CUDA."""
    return bool(use_amp and device.type == "cuda")


def format_environment_summary(device: torch.device) -> str:
    """Build a human-readable summary of library versions and compute device."""
    import cv2
    import pandas as pd
    import torchvision

    lines = [
        (
            f"torch {torch.__version__} | torchvision {torchvision.__version__} | "
            f"opencv {cv2.__version__} | pandas {pd.__version__}"
        ),
        f"Device: {device}",
    ]
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        lines.append(f"GPU: {props.name} | {props.total_memory / 1024**3:.1f} GB")
    else:
        lines.append("WARNING: no CUDA GPU detected; running on CPU.")
    return "\n".join(lines)
