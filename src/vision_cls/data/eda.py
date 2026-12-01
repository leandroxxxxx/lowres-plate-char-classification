"""Pure, framework-agnostic exploratory data analysis (EDA) functions for raw datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from vision_cls.data.config import EdaJobConfig


def analyze_class_distribution(
    df: pd.DataFrame,
    label_col: str,
    expected_classes: list[str] | None = None,
    min_samples_threshold: int | None = None,
    normalize_upper: bool = True,
    type_col: str | None = None,
) -> dict[str, Any]:
    """Summarize raw class frequencies, missing classes, scarce classes, and type consistency."""
    raw_series = df[label_col].dropna().astype(str)
    cleaned = raw_series.str.strip()
    if normalize_upper:
        cleaned = cleaned.str.upper()

    n_whitespace_or_case_drift = int((raw_series != cleaned).sum())
    counts = cleaned.value_counts()

    present_set = set(counts.index.tolist())
    missing_classes: list[str] = []
    unexpected_classes: list[str] = []
    if expected_classes is not None:
        missing_classes = [cls for cls in expected_classes if cls not in present_set]
        expected_set = set(expected_classes)
        unexpected_classes = sorted(present_set - expected_set)

    scarce_classes: dict[str, int] = {}
    if min_samples_threshold is not None:
        scarce = counts[counts < min_samples_threshold].sort_values()
        scarce_classes = {str(k): int(v) for k, v in scarce.items()}

    min_count = int(counts.min()) if len(counts) else 0
    max_count = int(counts.max()) if len(counts) else 0
    imbalance_ratio = round(float(max_count / min_count), 2) if min_count > 0 else None

    result: dict[str, Any] = {
        "n_labeled_rows": int(len(cleaned)),
        "n_classes_present": int(len(counts)),
        "n_whitespace_or_case_drift": n_whitespace_or_case_drift,
        "min_count": min_count,
        "min_class": str(counts.idxmin()) if len(counts) else None,
        "max_count": max_count,
        "max_class": str(counts.idxmax()) if len(counts) else None,
        "imbalance_ratio": imbalance_ratio,
        "counts_per_class": {str(k): int(v) for k, v in counts.items()},
        "missing_expected_classes": missing_classes,
        "unexpected_classes": unexpected_classes,
        "min_samples_threshold": min_samples_threshold,
        "scarce_classes": scarce_classes,
    }

    if type_col is not None and type_col in df.columns:
        valid_mask = df[label_col].notna() & df[type_col].notna()
        sub = pd.DataFrame(
            {
                "label": cleaned.loc[valid_mask],
                "type": df.loc[valid_mask, type_col].astype(str).str.strip(),
            }
        )
        types_per_label = sub.groupby("label")["type"].nunique()
        mixed_labels = sorted(types_per_label[types_per_label > 1].index.tolist())
        type_counts = {str(k): int(v) for k, v in sub["type"].value_counts().items()}
        classes_per_type = {
            str(t): int(n) for t, n in sub.groupby("type")["label"].nunique().items()
        }
        result["type_consistency"] = {
            "type_col": type_col,
            "rows_per_type": type_counts,
            "unique_classes_per_type": classes_per_type,
            "mixed_type_labels": mixed_labels,
            "is_consistent": len(mixed_labels) == 0,
        }

    return result


def _read_image_header(path: str) -> tuple[int, int, str]:
    """Read image dimensions and color mode from file header without decoding pixels."""
    with Image.open(path) as im:
        w, h = im.size
        return int(w), int(h), str(im.mode)


def inspect_image_headers(
    df: pd.DataFrame,
    path_col: str = "resolved_path",
    orig_w_col: str | None = None,
    orig_h_col: str | None = None,
    expected_aspect_ratio: float | None = None,
    aspect_ratio_tol: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect on-disk image headers and compare dimensions/aspect ratio against the manifest."""
    out_df = df.copy()
    valid_mask = out_df[path_col].notna()

    widths: list[float] = []
    heights: list[float] = []
    modes: list[str | None] = []
    unreadable_paths: list[str] = []

    for path in out_df[path_col]:
        if pd.isna(path):
            widths.append(np.nan)
            heights.append(np.nan)
            modes.append(None)
            continue
        try:
            w, h, mode = _read_image_header(str(path))
            widths.append(float(w))
            heights.append(float(h))
            modes.append(mode)
        except Exception:
            widths.append(np.nan)
            heights.append(np.nan)
            modes.append(None)
            unreadable_paths.append(str(path))

    out_df["file_w"] = widths
    out_df["file_h"] = heights
    out_df["file_mode"] = modes

    readable_mask = valid_mask & out_df["file_w"].notna() & out_df["file_h"].notna()
    readable_df = out_df.loc[readable_mask]

    mode_counts = {
        str(k): int(v) for k, v in readable_df["file_mode"].value_counts(dropna=True).items()
    }
    top_sizes = [
        {"width": int(w), "height": int(h), "count": int(cnt)}
        for (w, h), cnt in (
            readable_df.groupby(["file_w", "file_h"]).size().sort_values(ascending=False).head(5)
        ).items()
    ]

    summary: dict[str, Any] = {
        "n_inspected_images": int(len(readable_df)),
        "n_unreadable_images": int(len(unreadable_paths)),
        "unreadable_examples": unreadable_paths[:10],
        "mode_counts": mode_counts,
        "top_file_sizes": top_sizes,
    }

    # Compare on-disk dimensions with manifest-recorded original dimensions when available.
    has_orig_dims = (
        orig_w_col is not None
        and orig_h_col is not None
        and orig_w_col in out_df.columns
        and orig_h_col in out_df.columns
    )
    if has_orig_dims and len(readable_df) > 0:
        orig_w = pd.to_numeric(readable_df[orig_w_col], errors="coerce")
        orig_h = pd.to_numeric(readable_df[orig_h_col], errors="coerce")
        mismatch = (readable_df["file_w"] != orig_w) | (readable_df["file_h"] != orig_h)
        summary["manifest_vs_file_size"] = {
            "n_mismatches": int(mismatch.sum()),
            "mismatch_share": round(float(mismatch.mean()), 4),
        }
        ratio_source = (orig_w / orig_h).dropna()
        out_df["aspect_ratio"] = pd.to_numeric(out_df[orig_w_col], errors="coerce") / pd.to_numeric(
            out_df[orig_h_col], errors="coerce"
        )
    else:
        ratio_source = (readable_df["file_w"] / readable_df["file_h"]).dropna()
        out_df["aspect_ratio"] = out_df["file_w"] / out_df["file_h"]

    if len(ratio_source) > 0:
        ratio_info: dict[str, Any] = {
            "min": round(float(ratio_source.min()), 4),
            "median": round(float(ratio_source.median()), 4),
            "mean": round(float(ratio_source.mean()), 4),
            "std": round(float(ratio_source.std(ddof=0)), 4),
            "max": round(float(ratio_source.max()), 4),
        }
        if expected_aspect_ratio is not None:
            off_ratio = (
                (ratio_source - expected_aspect_ratio).abs() / expected_aspect_ratio
                > aspect_ratio_tol
            )
            ratio_info["expected"] = float(expected_aspect_ratio)
            ratio_info["relative_tolerance"] = float(aspect_ratio_tol)
            ratio_info["n_outliers"] = int(off_ratio.sum())
            ratio_info["outlier_share"] = round(float(off_ratio.mean()), 4)
        summary["aspect_ratio"] = ratio_info

    return out_df, summary


def analyze_numeric_feature(
    df: pd.DataFrame,
    col: str,
    target_value: int | float | None = None,
    n_bands: int = 4,
) -> dict[str, Any]:
    """Compute quantiles, candidate band edges, and upscale/downscale share for a numeric column."""
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(series) == 0:
        return {"column": col, "n_valid": 0}

    quantile_levels = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    quantiles = {
        f"q{int(q * 100):02d}": round(float(series.quantile(q)), 4) for q in quantile_levels
    }

    band_probs = np.linspace(0.0, 1.0, n_bands + 1)[1:-1]
    band_edges = [round(float(series.quantile(q)), 4) for q in band_probs]

    result: dict[str, Any] = {
        "column": col,
        "n_valid": int(len(series)),
        "mean": round(float(series.mean()), 4),
        "std": round(float(series.std(ddof=0)), 4),
        "quantiles": quantiles,
        "candidate_band_edges": band_edges,
    }
    if target_value is not None:
        up_share = float((series < target_value).mean())
        result["target_value"] = float(target_value)
        result["below_target_share"] = round(up_share, 4)
        result["at_or_above_target_share"] = round(1.0 - up_share, 4)

    return result


def analyze_group_monotonicity(
    df: pd.DataFrame,
    group_col: str,
    order_col: str,
    value_col: str,
    expected_trend: str | None = None,
    threshold: float = 0.5,
    min_points: int = 5,
) -> dict[str, Any]:
    """Measure per-group Spearman rank correlation between an order index and a numeric value."""
    sub = df[[group_col, order_col, value_col]].copy()
    sub[order_col] = pd.to_numeric(sub[order_col], errors="coerce")
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna()

    corrs: dict[str, float] = {}
    for gid, grp in sub.groupby(group_col):
        median_by_step = grp.groupby(order_col)[value_col].median()
        if len(median_by_step) < min_points or median_by_step.nunique() < 2:
            continue
        corr = median_by_step.index.to_series().corr(median_by_step, method="spearman")
        if pd.notna(corr):
            corrs[str(gid)] = float(corr)

    corr_series = pd.Series(corrs, dtype=float)
    result: dict[str, Any] = {
        "group_col": group_col,
        "order_col": order_col,
        "value_col": value_col,
        "n_total_groups": int(df[group_col].nunique(dropna=True)),
        "n_evaluated_groups": int(len(corr_series)),
    }
    if len(corr_series) == 0:
        return result

    result["spearman_summary"] = {
        "min": round(float(corr_series.min()), 4),
        "q25": round(float(corr_series.quantile(0.25)), 4),
        "median": round(float(corr_series.median()), 4),
        "mean": round(float(corr_series.mean()), 4),
        "q75": round(float(corr_series.quantile(0.75)), 4),
        "max": round(float(corr_series.max()), 4),
    }

    if expected_trend == "decreasing":
        suspicious = corr_series[corr_series > -threshold].sort_values(ascending=False)
    elif expected_trend == "increasing":
        suspicious = corr_series[corr_series < threshold].sort_values(ascending=True)
    else:
        suspicious = pd.Series(dtype=float)

    if expected_trend is not None:
        result["expected_trend"] = expected_trend
        result["threshold"] = float(threshold)
        result["n_suspicious_groups"] = int(len(suspicious))
        result["top_suspicious_groups"] = {
            str(k): round(float(v), 4) for k, v in suspicious.head(10).items()
        }

    return result


def run_eda(
    df: pd.DataFrame,
    config: EdaJobConfig,
    resolved_col: str = "resolved_path",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all configured raw-data EDA checks and return enriched metadata plus report."""
    data_cfg = config.dataset.data
    eda_cfg = config.eda
    report: dict[str, Any] = {}

    report["class_distribution"] = analyze_class_distribution(
        df=df,
        label_col=data_cfg.label_col,
        expected_classes=data_cfg.classes,
        min_samples_threshold=eda_cfg.min_samples_threshold,
        normalize_upper=data_cfg.normalize_labels_upper,
        type_col=data_cfg.type_col,
    )

    if data_cfg.group_col is not None and data_cfg.group_col in df.columns:
        group_counts = df[data_cfg.group_col].value_counts()
        top_shares = (group_counts / max(len(df), 1)).head(5)
        report["groups"] = {
            "group_col": data_cfg.group_col,
            "n_groups": int(len(group_counts)),
            "min_samples_per_group": int(group_counts.min()) if len(group_counts) else 0,
            "median_samples_per_group": float(group_counts.median()) if len(group_counts) else 0.0,
            "max_samples_per_group": int(group_counts.max()) if len(group_counts) else 0,
            "top_group_shares": {str(k): round(float(v), 4) for k, v in top_shares.items()},
        }

    enriched_df, header_summary = inspect_image_headers(
        df=df,
        path_col=resolved_col,
        orig_w_col=eda_cfg.orig_w_col,
        orig_h_col=eda_cfg.orig_h_col,
        expected_aspect_ratio=eda_cfg.expected_aspect_ratio,
        aspect_ratio_tol=eda_cfg.aspect_ratio_tol,
    )
    report["image_headers"] = header_summary

    size_col = eda_cfg.size_feature_col
    if size_col is not None and size_col in enriched_df.columns:
        report["size_feature"] = analyze_numeric_feature(
            df=enriched_df,
            col=size_col,
            target_value=data_cfg.input_h,
            n_bands=eda_cfg.n_quantile_bands,
        )

    if (
        data_cfg.group_col is not None
        and eda_cfg.order_col is not None
        and size_col is not None
        and all(c in enriched_df.columns for c in (data_cfg.group_col, eda_cfg.order_col, size_col))
    ):
        report["group_monotonicity"] = analyze_group_monotonicity(
            df=enriched_df,
            group_col=data_cfg.group_col,
            order_col=eda_cfg.order_col,
            value_col=size_col,
            expected_trend=eda_cfg.expected_trend,
            threshold=eda_cfg.monotonicity_threshold,
        )

    return enriched_df, report
