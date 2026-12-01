"""Read-only loading and integrity checks for local manifests and image directories."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from vision_cls.config import DatasetConfig


def _collect_required_columns(
    dataset_cfg: DatasetConfig,
    extra_required_cols: list[str | None] | None = None,
) -> list[str]:
    """Build the deduplicated list of manifest columns required by the caller."""
    candidates: list[str | None] = [
        dataset_cfg.data.id_col,
        dataset_cfg.data.path_col,
        dataset_cfg.data.label_col,
        dataset_cfg.data.group_col,
        dataset_cfg.data.type_col,
    ]
    if extra_required_cols:
        candidates.extend(extra_required_cols)

    seen: set[str] = set()
    ordered: list[str] = []
    for col in candidates:
        if col is not None and col not in seen:
            seen.add(col)
            ordered.append(col)
    return ordered


def load_raw_manifest(
    dataset_cfg: DatasetConfig,
    extra_required_cols: list[str | None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the local CSV manifest without filtering or mutating sample labels.

    Textual identifier/label columns are read explicitly as strings so values like
    "0" or "01" are never silently coerced into integers.
    """
    manifest_path = dataset_cfg.paths.manifest_path
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    text_cols = [
        col
        for col in (
            dataset_cfg.data.id_col,
            dataset_cfg.data.path_col,
            dataset_cfg.data.label_col,
            dataset_cfg.data.group_col,
            dataset_cfg.data.type_col,
        )
        if col is not None
    ]
    dtype_map = {col: str for col in text_cols}

    df = pd.read_csv(manifest_path, dtype=dtype_map)

    required_cols = _collect_required_columns(dataset_cfg, extra_required_cols)
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Manifest {manifest_path} is missing configured columns: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    null_counts = {col: int(df[col].isna().sum()) for col in required_cols}
    total_nulls = int(sum(null_counts.values()))
    id_col = dataset_cfg.data.id_col
    duplicate_ids = int(df[id_col].duplicated().sum())

    summary: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "required_columns": required_cols,
        "null_counts": null_counts,
        "total_nulls_in_required": total_nulls,
        "id_col": id_col,
        "id_is_unique": duplicate_ids == 0,
        "duplicate_id_count": duplicate_ids,
    }
    return df, summary


def resolve_local_images(
    df: pd.DataFrame,
    images_dir: str | Path,
    path_col: str,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg"),
    resolved_col: str = "resolved_path",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Index local image files and map each manifest row to its real on-disk path.

    Matching is performed by file name (ignoring original directory prefixes and
    Windows vs. POSIX separators) so manifests generated on another machine work
    without manual path rewriting. Missing rows are preserved with NaN in
    `resolved_col` so EDA can report them without silently dropping data.
    """
    root = Path(images_dir)
    if not root.exists():
        raise FileNotFoundError(f"Local images directory not found: {root}")

    all_files = [p for p in root.rglob("*") if p.is_file()]
    ext_counts = Counter(p.suffix.lower() for p in all_files)

    valid_exts = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    matching_files = sorted(p for p in all_files if p.suffix.lower() in valid_exts)

    name_to_path: dict[str, str] = {}
    duplicate_names: list[str] = []
    for path in matching_files:
        if path.name in name_to_path:
            duplicate_names.append(path.name)
        else:
            name_to_path[path.name] = str(path)

    if duplicate_names:
        raise ValueError(
            f"Found {len(duplicate_names)} duplicate image filenames under {root} "
            f"(examples: {duplicate_names[:5]}). Filename-based matching would be ambiguous."
        )

    out_df = df.copy()
    file_names = (
        out_df[path_col]
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.split("/")
        .str[-1]
    )
    out_df["file_name"] = file_names
    out_df[resolved_col] = file_names.map(name_to_path)

    missing_mask = out_df[resolved_col].isna()
    orphan_files = sorted(set(name_to_path) - set(file_names))
    subfolders = sorted({str(p.parent.relative_to(root)) for p in matching_files})
    total_size_mb = sum(p.stat().st_size for p in matching_files) / (1024**2)

    summary: dict[str, Any] = {
        "images_dir": str(root),
        "n_files_total": int(len(all_files)),
        "extension_counts": dict(sorted(ext_counts.items())),
        "n_matching_images": int(len(matching_files)),
        "total_size_mb": round(float(total_size_mb), 2),
        "n_subfolders": int(len(subfolders)),
        "sample_subfolders": subfolders[:5],
        "n_missing_manifest_images": int(missing_mask.sum()),
        "missing_examples": out_df.loc[missing_mask, "file_name"].head(10).tolist(),
        "n_orphan_disk_images": int(len(orphan_files)),
        "orphan_examples": orphan_files[:10],
    }
    return out_df, summary
