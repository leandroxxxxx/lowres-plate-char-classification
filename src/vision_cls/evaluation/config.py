"""Configuration schema and loader specific to post-training evaluation."""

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


@dataclass
class EvaluationConfig:
    """Post-training evaluation, quantile-band slicing, and error-analysis settings."""

    top_k: int = 3
    band_col: str | None = None
    n_bands: int = 4
    expected_confused_pairs: list[tuple[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"evaluation.top_k must be at least 1, got {self.top_k}.")
        if self.n_bands < 2:
            raise ValueError(f"evaluation.n_bands must be at least 2, got {self.n_bands}.")
        normalized_pairs: list[tuple[str, str]] = []
        for pair in self.expected_confused_pairs:
            if len(pair) != 2:
                raise ValueError(
                    f"Each entry in evaluation.expected_confused_pairs must have 2 labels, got {pair}."
                )
            normalized_pairs.append((str(pair[0]).strip(), str(pair[1]).strip()))
        self.expected_confused_pairs = normalized_pairs


@dataclass
class EvaluationJobConfig:
    """Combined dataset + evaluation configuration."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        return convert_tuples_to_lists(asdict(self))


def load_evaluation_config(
    path: str | Path,
    dataset_config_override: str | Path | None = None,
) -> EvaluationJobConfig:
    """Load an evaluation stage YAML config along with its referenced dataset config."""
    raw = load_yaml_mapping(path)
    validate_allowed_keys(raw, {"dataset_config", "evaluation"}, f"evaluation config '{path}'")
    dataset_cfg = resolve_dataset_config(raw, path, dataset_config_override)
    eval_cfg = build_section(EvaluationConfig, raw.get("evaluation"), "evaluation")
    return EvaluationJobConfig(dataset=dataset_cfg, evaluation=eval_cfg)


def save_evaluation_config(config: EvaluationJobConfig, path: str | Path) -> Path:
    """Save an evaluation config snapshot to YAML."""
    return save_yaml_mapping(config.to_dict(), path)
