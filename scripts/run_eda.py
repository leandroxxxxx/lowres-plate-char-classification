"""CLI entrypoint for read-only raw dataset validation and exploratory data analysis (EDA)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vision_cls.data.config import load_eda_config
from vision_cls.data.eda import run_eda
from vision_cls.data.raw_loader import load_raw_manifest, resolve_local_images
from vision_cls.utils.io import ensure_dir, save_json
from vision_cls.visualization.eda_plots import generate_eda_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect local raw manifest and images without modifying or preprocessing data."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eda.yaml"),
        help="Path to the EDA YAML configuration file.",
    )
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=None,
        help="Optional override for the shared dataset YAML configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for EDA report and plot output directory.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating matplotlib diagnostic plots.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots interactively in addition to saving them.",
    )
    return parser.parse_args()


def _print_summary(report: dict[str, Any]) -> None:
    """Print a concise, human-readable overview of raw-data EDA findings."""
    manifest = report["manifest"]
    files = report["local_images"]
    cls = report["class_distribution"]
    headers = report["image_headers"]

    print("=== RAW MANIFEST ===")
    print(f"Path: {manifest['manifest_path']} | rows: {manifest['n_rows']}")
    print(
        f"Nulls in required columns: {manifest['total_nulls_in_required']} | "
        f"unique IDs ({manifest['id_col']}): {manifest['id_is_unique']}"
    )

    print("\n=== LOCAL IMAGES ===")
    print(
        f"Directory: {files['images_dir']} | matching images: {files['n_matching_images']} "
        f"({files['total_size_mb']:.2f} MB) | extensions: {files['extension_counts']}"
    )
    print(
        f"Missing manifest images: {files['n_missing_manifest_images']} | "
        f"orphan disk images: {files['n_orphan_disk_images']}"
    )

    print("\n=== CLASS DISTRIBUTION (RAW) ===")
    print(
        f"Present classes: {cls['n_classes_present']} | "
        f"min: {cls['min_count']} ({cls['min_class']}) | "
        f"max: {cls['max_count']} ({cls['max_class']}) | "
        f"imbalance ratio: {cls['imbalance_ratio']}x"
    )
    if cls["missing_expected_classes"]:
        print(f"Missing expected classes (0 samples): {cls['missing_expected_classes']}")
    if cls["unexpected_classes"]:
        print(f"Unexpected classes outside expected list: {cls['unexpected_classes']}")
    if cls["scarce_classes"]:
        print(
            f"Scarce classes (< {cls['min_samples_threshold']} samples, candidates for manual exclusion): "
            f"{cls['scarce_classes']}"
        )
    if "type_consistency" in cls:
        tc = cls["type_consistency"]
        print(
            f"Type consistency ({tc['type_col']}): consistent={tc['is_consistent']} | "
            f"classes per type={tc['unique_classes_per_type']}"
        )

    print("\n=== IMAGE HEADERS & GEOMETRY ===")
    print(f"Inspected: {headers['n_inspected_images']} | modes: {headers['mode_counts']}")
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

    if "size_feature" in report:
        sf = report["size_feature"]
        print(f"\n=== SIZE FEATURE ({sf['column']}) ===")
        print(f"Quantiles: {sf.get('quantiles')}")
        print(f"Candidate band edges: {sf.get('candidate_band_edges')}")
        if "below_target_share" in sf:
            print(
                f"Upscaled (< {sf['target_value']:.0f}): {sf['below_target_share']:.1%} | "
                f"downscaled/equal: {sf['at_or_above_target_share']:.1%}"
            )

    if "group_monotonicity" in report:
        gm = report["group_monotonicity"]
        print(f"\n=== GROUP MONOTONICITY ({gm['order_col']} vs {gm['value_col']}) ===")
        print(
            f"Evaluated groups: {gm['n_evaluated_groups']} / {gm['n_total_groups']} | "
            f"Spearman summary: {gm.get('spearman_summary')}"
        )
        if "n_suspicious_groups" in gm:
            print(
                f"Groups failing expected '{gm['expected_trend']}' trend: "
                f"{gm['n_suspicious_groups']}"
            )


def main() -> None:
    args = parse_args()
    config = load_eda_config(args.config, dataset_config_override=args.dataset_config)
    output_dir = ensure_dir(args.output_dir or config.output_dir)

    extra_cols = [
        config.eda.orig_w_col,
        config.eda.orig_h_col,
        config.eda.size_feature_col,
        config.eda.order_col,
    ]
    raw_df, manifest_summary = load_raw_manifest(config.dataset, extra_required_cols=extra_cols)
    resolved_df, images_summary = resolve_local_images(
        df=raw_df,
        images_dir=config.dataset.paths.images_path,
        path_col=config.dataset.data.path_col,
        extensions=config.dataset.data.image_extensions,
    )
    enriched_df, eda_report = run_eda(resolved_df, config)

    full_report = {
        "manifest": manifest_summary,
        "local_images": images_summary,
        **eda_report,
    }
    report_path = save_json(full_report, output_dir / "eda_report.json")
    _print_summary(full_report)
    print(f"\nSaved EDA report to {report_path}")

    should_plot = config.eda.save_plots and not args.no_plots
    if should_plot:
        saved_plots = generate_eda_plots(
            df=enriched_df,
            config=config,
            output_dir=output_dir,
            show=args.show_plots or config.eda.show_plots,
        )
        print("Saved EDA plots:")
        for plot_path in saved_plots:
            print(f"  - {plot_path}")


if __name__ == "__main__":
    main()
