"""Diagnostic plots for raw-data exploratory data analysis (EDA).

All plotting functions display inline by default (ideal for Jupyter notebooks) and
optionally save to disk when `save_path` is provided.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vision_cls.data.config import EdaJobConfig
from vision_cls.utils.io import ensure_dir


def _finalize_figure(
    fig: plt.Figure,
    save_path: Path | None = None,
    show: bool = True,
) -> Path | None:
    """Save and/or display a matplotlib figure cleanly without duplicate notebook renders."""
    fig.tight_layout()
    if save_path is not None:
        ensure_dir(save_path.parent)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def _read_image_for_display(path: str, in_channels: int) -> np.ndarray:
    """Read an image preserving true pixel intensity values for visual inspection."""
    if in_channels == 1:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img is None:
        raise IOError(f"Could not read image for display: {path}")
    return img


def plot_class_counts(
    df: pd.DataFrame,
    label_col: str,
    normalize_upper: bool = True,
    min_samples_threshold: int | None = None,
    save_path: Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot bar chart of raw sample counts per class, highlighting scarce classes."""
    labels = df[label_col].dropna().astype(str).str.strip()
    if normalize_upper:
        labels = labels.str.upper()
    counts = labels.value_counts()

    colors = [
        "tab:red" if (min_samples_threshold is not None and cnt < min_samples_threshold) else "tab:blue"
        for cnt in counts.values
    ]

    fig, ax = plt.subplots(figsize=(max(9, len(counts) * 0.35), 4.0))
    ax.bar(counts.index.astype(str), counts.values, color=colors)
    if min_samples_threshold is not None:
        ax.axhline(
            min_samples_threshold,
            color="tab:red",
            linestyle="--",
            label=f"threshold = {min_samples_threshold}",
        )
        ax.legend()
    ax.set_title("Raw samples per class")
    ax.set_ylabel("samples")
    ax.tick_params(axis="x", rotation=45 if len(counts) > 20 else 0)
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_size_and_ratio_histograms(
    df: pd.DataFrame,
    size_col: str | None = None,
    target_height: int | None = None,
    aspect_ratio_col: str = "aspect_ratio",
    expected_aspect_ratio: float | None = None,
    save_path: Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot histograms for the configured size feature and image aspect ratio."""
    has_size = size_col is not None and size_col in df.columns
    has_ratio = aspect_ratio_col in df.columns and df[aspect_ratio_col].notna().any()
    if not has_size and not has_ratio:
        return None

    n_panels = int(has_size) + int(has_ratio)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 3.8), squeeze=False)
    ax_idx = 0

    if has_size:
        ax = axes[0, ax_idx]
        values = pd.to_numeric(df[size_col], errors="coerce").dropna()
        ax.hist(values, bins=40)
        if target_height is not None:
            ax.axvline(
                target_height,
                color="red",
                linestyle="--",
                label=f"target height = {target_height}",
            )
            ax.legend()
        ax.set_title(f"Distribution of {size_col}")
        ax.set_xlabel(size_col)
        ax_idx += 1

    if has_ratio:
        ax = axes[0, ax_idx]
        ratios = pd.to_numeric(df[aspect_ratio_col], errors="coerce").dropna()
        ax.hist(ratios, bins=40)
        if expected_aspect_ratio is not None:
            ax.axvline(
                expected_aspect_ratio,
                color="red",
                linestyle="--",
                label=f"expected ({expected_aspect_ratio:.4f})",
            )
            ax.legend()
        ax.set_title("Aspect ratio (width / height)")
        ax.set_xlabel("w / h")

    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_class_extremes_grid(
    df: pd.DataFrame,
    label_col: str,
    path_col: str = "resolved_path",
    sort_col: str | None = None,
    in_channels: int = 1,
    normalize_upper: bool = True,
    classes_per_row: int = 5,
    save_path: Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot highest-value vs. lowest-value image examples for each present class.

    For grayscale inputs, vmin/vmax are pinned to [0, 255] so matplotlib does not
    auto-stretch contrast and hide real brightness levels.
    """
    valid = df[df[path_col].notna()].copy()
    if len(valid) == 0:
        return None

    valid["_label"] = valid[label_col].astype(str).str.strip()
    if normalize_upper:
        valid["_label"] = valid["_label"].str.upper()

    has_sort = sort_col is not None and sort_col in valid.columns
    if has_sort:
        valid["_sort_val"] = pd.to_numeric(valid[sort_col], errors="coerce")

    labels = sorted(valid["_label"].unique())
    n_rows = int(np.ceil(len(labels) / classes_per_row))
    cols_per_class = 2 if has_sort else 1
    fig, axes = plt.subplots(
        n_rows,
        classes_per_row * cols_per_class,
        figsize=(classes_per_row * cols_per_class * 1.4, max(2.6, n_rows * 2.5)),
        squeeze=False,
    )
    for ax in axes.ravel():
        ax.axis("off")

    for i, lab in enumerate(labels):
        r, c = divmod(i, classes_per_row)
        sub = valid[valid["_label"] == lab]
        if has_sort:
            sub = sub.dropna(subset=["_sort_val"]).sort_values("_sort_val")
            if len(sub) == 0:
                continue
            picks = [sub.iloc[-1], sub.iloc[0]]
        else:
            picks = [sub.iloc[0]]

        for j, row in enumerate(picks):
            ax = axes[r, c * cols_per_class + j]
            img = _read_image_for_display(str(row[path_col]), in_channels=in_channels)
            if in_channels == 1:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(img)
            if has_sort:
                ax.set_title(f"{lab} ({sort_col}={row['_sort_val']:.0f})", fontsize=8)
            else:
                ax.set_title(f"{lab}", fontsize=9)

    title = (
        f"Class examples: highest vs. lowest {sort_col}"
        if has_sort
        else "Representative raw sample per class"
    )
    fig.suptitle(title, fontsize=11, y=1.01)
    return _finalize_figure(fig, save_path=save_path, show=show)


def plot_top_group_trends(
    df: pd.DataFrame,
    group_col: str,
    order_col: str,
    value_col: str,
    top_k: int = 4,
    save_path: Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot median numeric feature trajectory along order_col for the largest groups."""
    sub = df[[group_col, order_col, value_col]].copy()
    sub[order_col] = pd.to_numeric(sub[order_col], errors="coerce")
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna()
    if len(sub) == 0:
        return None

    top_groups = sub[group_col].value_counts().head(top_k).index.tolist()
    if not top_groups:
        return None

    fig, axes = plt.subplots(1, len(top_groups), figsize=(3.5 * len(top_groups), 3.2), sharey=True)
    if len(top_groups) == 1:
        axes = [axes]

    for ax, gid in zip(axes, top_groups):
        grp = sub[sub[group_col] == gid]
        series = grp.groupby(order_col)[value_col].median()
        ax.plot(series.index, series.values, marker=".", linestyle="-")
        ax.set_title(f"{gid}\n(n={len(grp)})", fontsize=8)
        ax.set_xlabel(order_col)

    axes[0].set_ylabel(f"median {value_col}")
    return _finalize_figure(fig, save_path=save_path, show=show)


def show_eda_plots(
    df: pd.DataFrame,
    config: EdaJobConfig,
    resolved_col: str = "resolved_path",
    output_dir: str | Path | None = None,
    show: bool = True,
) -> list[Path]:
    """Render all applicable EDA plots inline and optionally save them when `output_dir` is set."""
    data_cfg = config.dataset.data
    eda_cfg = config.eda
    out_dir = ensure_dir(output_dir) if output_dir is not None else None
    saved: list[Path] = []

    p1 = plot_class_counts(
        df=df,
        label_col=data_cfg.label_col,
        normalize_upper=data_cfg.normalize_labels_upper,
        min_samples_threshold=eda_cfg.min_samples_threshold,
        save_path=(out_dir / "class_counts.png") if out_dir else None,
        show=show,
    )
    if p1 is not None:
        saved.append(p1)

    p2 = plot_size_and_ratio_histograms(
        df=df,
        size_col=eda_cfg.size_feature_col,
        target_height=data_cfg.input_h,
        expected_aspect_ratio=eda_cfg.expected_aspect_ratio,
        save_path=(out_dir / "size_and_aspect_ratio.png") if out_dir else None,
        show=show,
    )
    if p2 is not None:
        saved.append(p2)

    p3 = plot_class_extremes_grid(
        df=df,
        label_col=data_cfg.label_col,
        path_col=resolved_col,
        sort_col=eda_cfg.size_feature_col,
        in_channels=data_cfg.in_channels,
        normalize_upper=data_cfg.normalize_labels_upper,
        save_path=(out_dir / "class_extremes_grid.png") if out_dir else None,
        show=show,
    )
    if p3 is not None:
        saved.append(p3)

    if (
        data_cfg.group_col is not None
        and eda_cfg.order_col is not None
        and eda_cfg.size_feature_col is not None
        and all(
            c in df.columns
            for c in (data_cfg.group_col, eda_cfg.order_col, eda_cfg.size_feature_col)
        )
    ):
        p4 = plot_top_group_trends(
            df=df,
            group_col=data_cfg.group_col,
            order_col=eda_cfg.order_col,
            value_col=eda_cfg.size_feature_col,
            top_k=eda_cfg.top_groups_to_plot,
            save_path=(out_dir / "top_group_trends.png") if out_dir else None,
            show=show,
        )
        if p4 is not None:
            saved.append(p4)

    return saved
