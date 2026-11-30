"""Generic filesystem and JSON serialization utilities."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and any missing parents) if it does not exist."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Serialize a dictionary as formatted UTF-8 JSON."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return out_path


def load_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object from disk."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"JSON file not found: {in_path}")
    with in_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def backup_file(src: str | Path, backup_dir: str | Path | None) -> Path | None:
    """Copy a file into an optional backup directory (e.g. mounted cloud storage).

    Returns the destination path when a backup is written, or None when disabled.
    """
    if backup_dir is None:
        return None
    src_path = Path(src)
    if not src_path.exists():
        raise FileNotFoundError(f"Cannot back up missing file: {src_path}")
    dest_dir = ensure_dir(backup_dir)
    dest_path = dest_dir / src_path.name
    shutil.copy2(src_path, dest_path)
    return dest_path
