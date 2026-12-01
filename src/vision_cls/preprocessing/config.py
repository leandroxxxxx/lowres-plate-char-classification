"""Configuration schema and loader specific to pre-training preprocessing & normalization."""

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

VALID_SPLIT_STRATEGIES = {"group", "stratified"}


@dataclass
class SplitConfig:
    """Train/validation/test splitting parameters."""

    strategy: str = "stratified"
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15

    def __post_init__(self) -> None:
        if self.strategy not in VALID_SPLIT_STRATEGIES:
            raise ValueError(
                f"Unknown split.strategy '{self.strategy}'. "
                f"Expected one of {sorted(VALID_SPLIT_STRATEGIES)}."
            )
        for name, value in (
            ("train_frac", self.train_frac),
            ("val_frac", self.val_frac),
            ("test_frac", self.test_frac),
        ):
            if not (0.0 < value < 1.0):
                raise ValueError(f"split.{name} must be strictly between 0 and 1, got {value}.")
        total = self.train_frac + self.val_frac + self.test_frac
        if abs(total - 1.0) >= 1e-9:
            raise ValueError(
                f"Split fractions must sum to 1.0, got {total:.9f} "
                f"({self.train_frac} + {self.val_frac} + {self.test_frac})."
            )


@dataclass
class NormalizationConfig:
    """Pixel scaling and standardization settings (always fit on train split only)."""

    scale_to_unit: bool = True
    standardize: bool = True
    output_filename: str = "normalization.json"


@dataclass
class PreprocessingConfig:
    """Pre-training label filtering, split, and normalization parameters."""

    seed: int = 42
    # Classes to drop manually before training (identified during raw EDA).
    excluded_labels: list[str] = field(default_factory=list)
    drop_missing_images: bool = True
    split: SplitConfig = field(default_factory=SplitConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError(f"preprocessing.seed must be non-negative, got {self.seed}.")
        self.excluded_labels = [str(label).strip() for label in self.excluded_labels]


@dataclass
class PreprocessingJobConfig:
    """Combined dataset + preprocessing configuration."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)

    def __post_init__(self) -> None:
        if self.preprocessing.split.strategy == "group" and not self.dataset.data.group_col:
            raise ValueError("split.strategy='group' requires dataset.data.group_col to be set.")
        if self.dataset.data.normalize_labels_upper:
            self.preprocessing.excluded_labels = [
                label.upper() for label in self.preprocessing.excluded_labels
            ]

    @property
    def output_dir(self) -> Path:
        return self.dataset.paths.artifacts_path / "preprocessing"

    def to_dict(self) -> dict[str, Any]:
        return convert_tuples_to_lists(asdict(self))


def load_preprocessing_config(
    path: str | Path,
    dataset_config_override: str | Path | None = None,
) -> PreprocessingJobConfig:
    """Load a preprocessing stage YAML config along with its referenced dataset config."""
    raw = load_yaml_mapping(path)
    validate_allowed_keys(
        raw,
        {"dataset_config", "preprocessing", "split", "normalization"},
        f"preprocessing config '{path}'",
    )
    dataset_cfg = resolve_dataset_config(raw, path, dataset_config_override)
    prep_raw = dict(raw.get("preprocessing") or {})
    prep_raw["split"] = build_section(SplitConfig, raw.get("split"), "split")
    prep_raw["normalization"] = build_section(
        NormalizationConfig, raw.get("normalization"), "normalization"
    )
    prep_cfg = build_section(PreprocessingConfig, prep_raw, "preprocessing")
    return PreprocessingJobConfig(dataset=dataset_cfg, preprocessing=prep_cfg)


def save_preprocessing_config(config: PreprocessingJobConfig, path: str | Path) -> Path:
    """Save a preprocessing config snapshot to YAML."""
    return save_yaml_mapping(config.to_dict(), path)
