"""Reproducibility, hardware detection, and runtime environment reporting for Keras."""

from __future__ import annotations

import os
import random


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and Keras random number generators."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import keras

        keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def get_available_gpus() -> list[str]:
    """Return names of available TensorFlow/Keras GPU devices (empty list on CPU-only)."""
    try:
        import tensorflow as tf

        return [device.name for device in tf.config.list_physical_devices("GPU")]
    except ImportError:
        return []


def configure_mixed_precision(use_amp: bool) -> bool:
    """Enable float16 mixed precision in Keras when requested and a GPU is available.

    Returns True if mixed precision was activated, False otherwise.
    """
    gpus = get_available_gpus()
    if use_amp and gpus:
        import keras

        keras.mixed_precision.set_global_policy("mixed_float16")
        return True
    return False


def format_environment_summary() -> str:
    """Build a human-readable summary of installed ML libraries and compute devices."""
    versions: list[str] = []
    for pkg_name, import_name in (
        ("keras", "keras"),
        ("tensorflow", "tensorflow"),
        ("opencv", "cv2"),
        ("pandas", "pandas"),
    ):
        try:
            mod = __import__(import_name)
            versions.append(f"{pkg_name} {getattr(mod, '__version__', 'unknown')}")
        except ImportError:
            versions.append(f"{pkg_name} (not installed)")

    gpus = get_available_gpus()
    lines = [" | ".join(versions)]
    if gpus:
        lines.append(f"GPUs detected ({len(gpus)}): {', '.join(gpus)}")
    else:
        lines.append("WARNING: no GPU detected; running on CPU.")
    return "\n".join(lines)
