"""Configuration schema and loader specific to raw-data EDA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vision_cls.config import (
    DatasetConfig,
    build_section,
    convert_tuples_to_lists,
    load_yaml_mapping,
    resolve_dataset_config,
    save_yaml_mapping,
    validate_allowed_keys,
)

VALID_TRENDS = {"decreasing", "increasing"}


@dataclass
class EdaConfig:
    """Raw-data exploratory analysis and diagnostic plot settings."""

    min_samples_threshold: int | None = None
    orig_w_col: str | None = None
    orig_h_col: str | None = None
    expected_aspect_ratio: float | None = None
    aspect_ratio_tol: float = 0.05
    size_feature_col: str | None = None
    order_col: str | None = None
    expected_trend: str | None = None
    monotonicity_threshold: float = 0.5
    n_quantile_bands: int = 4
    top_groups_to_plot: int = 4
    save_plots: bool = True
    show_plots: bool = False

    def __post_init__(self) -> None:
        if self.min_samples_threshold is not None and self.min_samples_threshold <= 0:
            raise ValueError(
                "eda.min_samples_threshold must be positive or None, "
                f"got {self.min_samples_threshold}."
            )
        if self.expected_aspect_ratio is not None and self.expected_aspect_ratio <= 0:
            raise ValueError(
                "eda.expected_aspect_ratio must be positive or None, "
                f"got {self.expected_aspect_ratio}."
            )
        if self.aspect_ratio_tol <= 0:
            raise ValueError(
                f"eda.aspect_ratio_tol must be positive, got {self.aspect_ratio_tol}."
            )
        if self.expected_trend is not None and self.expected_trend not in VALID_TRENDS:
            raise ValueError(
                f"Unknown eda.expected_trend '{self.expected_trend}'. "
                f"Expected one of {sorted(VALID_TRENDS)} or None."
            )
        if not (0.0 <= self.monotonicity_threshold <= 1.0):
            raise ValueError(
                "eda.monotonicity_threshold must be in [0, 1], "
                f"got {self.monotonicity_threshold}."
            )
        if self.n_quantile_bands < 2:
            raise ValueError(
                f"eda.n_quantile_bands must be at least 2, got {self.n_quantile_bands}."
            )
        if self.top_groups_to_plot < 1:
            raise ValueError(
                f"eda.top_groups_to_plot must be at least 1, got {self.top_groups_to_plot}."
            )


@dataclass
class EdaJobConfig:
    """Combined dataset + EDA configuration for running the EDA stage."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    eda: EdaConfig = field(default_factory=EdaConfig)

    @property
    def output_dir(self) -> Path:
        return self.dataset.paths.artifacts_path / "eda"

    def to_dict(self) -> dict[str, Any]:
        return convert_tuples_to_lists(asdict(self))


def load_eda_config(
    path: str | Path,
    dataset_config_override: str | Path | None = None,
) -> EdaJobConfig:
    """Load an EDA stage YAML config along with its referenced dataset config."""
    raw = load_yaml_mapping(path)
    validate_allowed_keys(raw, {"dataset_config", "eda"}, f"EDA config '{path}'")
    dataset_cfg = resolve_dataset_config(raw, path, dataset_config_override)
    eda_cfg = build_section(EdaConfig, raw.get("eda"), "eda")
    return EdaJobConfig(dataset=dataset_cfg, eda=eda_cfg)


def save_eda_config(config: EdaJobConfig, path: str | Path) -> Path:
    """Save an EDA config snapshot to YAML."""
    return save_yaml_mapping(config.to_dict(), path)
