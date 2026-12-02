"""High-level presentation helpers for thin EDA notebooks (Jupyter and Jupytext).

Keeps formatting, table construction, printing, and plotting calls in plain Python
so notebooks remain one-line-per-section presentation shells.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from vision_cls.data.config import EdaJobConfig, load_eda_config
from vision_cls.data.eda import run_eda
from vision_cls.data.raw_loader import load_raw_manifest, resolve_local_images
from vision_cls.visualization.eda_plots import (
    plot_class_counts,
    plot_class_extremes_grid,
    plot_size_and_ratio_histograms,
    plot_top_group_trends,
)


@dataclass
class EdaSession:
    """In-memory bundle returned by `run_eda_session` and consumed by display helpers."""

    project_root: Path
    config: EdaJobConfig
    raw_df: pd.DataFrame
    enriched_df: pd.DataFrame
    manifest_summary: dict[str, Any]
    images_summary: dict[str, Any]
    report: dict[str, Any]


def _display(obj: Any) -> None:
    """Display rich objects in IPython/Jupyter, falling back to plain print elsewhere."""
    try:
        from IPython.display import display

        display(obj)
    except ImportError:
        print(obj)


def _locate_project_root(config_path: str | Path) -> Path:
    """Find the repository root so relative config/data paths work from `notebooks/` too."""
    cfg_rel = Path(config_path)
    cwd = Path.cwd()
    for candidate in (cwd, cwd.parent, cwd.parent.parent):
        if (candidate / cfg_rel).exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return cwd


def run_eda_session(
    config_path: str | Path = "configs/eda.yaml",
    dataset_config_override: str | Path | None = None,
) -> EdaSession:
    """Load local raw data, run read-only EDA checks, and return an `EdaSession`."""
    project_root = _locate_project_root(config_path)
    if Path.cwd() != project_root:
        os.chdir(project_root)

    config = load_eda_config(config_path, dataset_config_override=dataset_config_override)
    data_cfg = config.dataset.data
    eda_cfg = config.eda

    extra_cols = [
        eda_cfg.orig_w_col,
        eda_cfg.orig_h_col,
        eda_cfg.size_feature_col,
        eda_cfg.order_col,
    ]
    raw_df, manifest_summary = load_raw_manifest(config.dataset, extra_required_cols=extra_cols)
    resolved_df, images_summary = resolve_local_images(
        df=raw_df,
        images_dir=config.dataset.paths.images_path,
        path_col=data_cfg.path_col,
        extensions=data_cfg.image_extensions,
    )
    enriched_df, report = run_eda(resolved_df, config)

    print(f"Project root: {project_root}")
    print(f"Manifest:     {config.dataset.paths.manifest_path}")
    print(f"Images dir:   {config.dataset.paths.images_path}")
    print(
        f"Target input: {data_cfg.input_w} x {data_cfg.input_h} (W x H) | "
        f"channels: {data_cfg.in_channels}"
    )

    return EdaSession(
        project_root=project_root,
        config=config,
        raw_df=raw_df,
        enriched_df=enriched_df,
        manifest_summary=manifest_summary,
        images_summary=images_summary,
        report=report,
    )


def show_manifest_section(session: EdaSession, n_preview: int = 5) -> None:
    """Display raw manifest integrity stats, local image matching, and sample rows."""
    manifest = session.manifest_summary
    files = session.images_summary

    print(f"Manifest rows:            {manifest['n_rows']}")
    print(
        f"Nulls in required cols:   {manifest['total_nulls_in_required']} | "
        f"unique IDs ({manifest['id_col']}): {manifest['id_is_unique']}"
    )
    print(
        f"Matching local images:    {files['n_matching_images']} "
        f"({files['total_size_mb']:.2f} MB) | extensions: {files['extension_counts']}"
    )
    print(
        f"Missing manifest images:  {files['n_missing_manifest_images']} | "
        f"orphan disk images: {files['n_orphan_disk_images']}"
    )
    if files["missing_examples"]:
        print(f"Missing examples:         {files['missing_examples'][:5]}")
    if files["orphan_examples"]:
        print(f"Orphan examples:          {files['orphan_examples'][:5]}")

    _display(session.enriched_df.head(n_preview))


def show_class_section(session: EdaSession, save_path: Path | None = None) -> None:
    """Display class balance stats, missing/scarce classes, bar chart, and count table."""
    data_cfg = session.config.dataset.data
    eda_cfg = session.config.eda
    cls_info = session.report["class_distribution"]

    print(
        f"Present classes:          {cls_info['n_classes_present']} | "
        f"min: {cls_info['min_count']} ({cls_info['min_class']}) | "
        f"max: {cls_info['max_count']} ({cls_info['max_class']}) | "
        f"imbalance ratio: {cls_info['imbalance_ratio']}x"
    )
    print(f"Missing expected classes: {cls_info['missing_expected_classes']}")
    if cls_info["unexpected_classes"]:
        print(f"Unexpected classes:       {cls_info['unexpected_classes']}")
    if cls_info["min_samples_threshold"] is not None:
        print(
            f"Scarce classes (< {cls_info['min_samples_threshold']} samples, "
            f"candidates for manual exclusion): {cls_info['scarce_classes']}"
        )
    if "type_consistency" in cls_info:
        tc = cls_info["type_consistency"]
        print(
            f"Type consistency ({tc['type_col']}): consistent={tc['is_consistent']} | "
            f"classes per type={tc['unique_classes_per_type']}"
        )

    plot_class_counts(
        df=session.enriched_df,
        label_col=data_cfg.label_col,
        normalize_upper=data_cfg.normalize_labels_upper,
        min_samples_threshold=eda_cfg.min_samples_threshold,
        save_path=save_path,
        show=True,
    )
    _display(pd.Series(cls_info["counts_per_class"], name="count").to_frame().T)


def show_geometry_section(session: EdaSession, save_path: Path | None = None) -> None:
    """Display image header modes, aspect ratio, size quantiles, histograms, and top sizes."""
    data_cfg = session.config.dataset.data
    eda_cfg = session.config.eda
    headers = session.report["image_headers"]

    print(f"Inspected images: {headers['n_inspected_images']} | modes: {headers['mode_counts']}")
    if "manifest_vs_file_size" in headers:
        mvf = headers["manifest_vs_file_size"]
        print(
            f"File size differs from manifest: {mvf['n_mismatches']} "
            f"({mvf['mismatch_share']:.1%})"
        )
    if "aspect_ratio" in headers:
        ar = headers["aspect_ratio"]
        msg = f"Aspect ratio (w/h): median={ar['median']} | min={ar['min']} | max={ar['max']}"
        if "n_outliers" in ar:
            msg += f" | outliers (> {ar['relative_tolerance']:.0%} off): {ar['n_outliers']}"
        print(msg)

    if "size_feature" in session.report:
        sf = session.report["size_feature"]
        print(f"\nSize feature ({sf['column']}) quantiles: {sf.get('quantiles')}")
        print(f"Candidate band edges: {sf.get('candidate_band_edges')}")
        if "below_target_share" in sf:
            print(
                f"Upscaled (< {sf['target_value']:.0f}): {sf['below_target_share']:.1%} | "
                f"downscaled/equal: {sf['at_or_above_target_share']:.1%}"
            )

    plot_size_and_ratio_histograms(
        df=session.enriched_df,
        size_col=eda_cfg.size_feature_col,
        target_height=data_cfg.input_h,
        expected_aspect_ratio=eda_cfg.expected_aspect_ratio,
        save_path=save_path,
        show=True,
    )
    if headers["top_file_sizes"]:
        _display(pd.DataFrame(headers["top_file_sizes"]))


def show_extremes_section(session: EdaSession, save_path: Path | None = None) -> None:
    """Display visual grid comparing highest vs. lowest examples for each class."""
    data_cfg = session.config.dataset.data
    eda_cfg = session.config.eda
    plot_class_extremes_grid(
        df=session.enriched_df,
        label_col=data_cfg.label_col,
        path_col="resolved_path",
        sort_col=eda_cfg.size_feature_col,
        in_channels=data_cfg.in_channels,
        normalize_upper=data_cfg.normalize_labels_upper,
        save_path=save_path,
        show=True,
    )


def show_monotonicity_section(session: EdaSession, save_path: Path | None = None) -> None:
    """Display per-group Spearman monotonicity diagnostics and top group trajectories."""
    if "group_monotonicity" not in session.report:
        print(
            "Group monotonicity check skipped "
            "(group_col / order_col / size_feature_col not configured)."
        )
        return

    data_cfg = session.config.dataset.data
    eda_cfg = session.config.eda
    gm = session.report["group_monotonicity"]

    print(
        f"Evaluated groups: {gm['n_evaluated_groups']} / {gm['n_total_groups']} | "
        f"Spearman summary: {gm.get('spearman_summary')}"
    )
    if "n_suspicious_groups" in gm:
        print(
            f"Groups failing expected '{gm['expected_trend']}' trend: "
            f"{gm['n_suspicious_groups']}"
        )
        if gm["top_suspicious_groups"]:
            _display(pd.Series(gm["top_suspicious_groups"], name="spearman_corr").to_frame())

    plot_top_group_trends(
        df=session.enriched_df,
        group_col=data_cfg.group_col,
        order_col=eda_cfg.order_col,
        value_col=eda_cfg.size_feature_col,
        top_k=eda_cfg.top_groups_to_plot,
        save_path=save_path,
        show=True,
    )
