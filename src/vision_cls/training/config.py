"""Configuration schema and loader specific to model architecture and training."""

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

VALID_SCHEDULERS = {"cosine", "onecycle"}


@dataclass
class ExperimentConfig:
    """Training run identity and random seed."""

    run_name: str = "baseline"
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.run_name or not self.run_name.strip():
            raise ValueError("experiment.run_name must be a non-empty string.")
        if self.seed < 0:
            raise ValueError(f"experiment.seed must be non-negative, got {self.seed}.")


@dataclass
class ModelConfig:
    """Neural network architecture settings."""

    architecture: str = "resnet18"
    use_pretrained: bool = True

    def __post_init__(self) -> None:
        if not self.architecture or not self.architecture.strip():
            raise ValueError("model.architecture must be a non-empty string.")
        self.architecture = self.architecture.strip().lower()


@dataclass
class TrainingConfig:
    """Optimization, scheduling, precision, and class weighting settings."""

    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    scheduler: str = "cosine"
    early_stop_patience: int | None = 8
    use_amp: bool = True
    use_class_weights: bool = False
    class_weight_power: float = 1.0

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"training.batch_size must be positive, got {self.batch_size}.")
        if self.epochs <= 0:
            raise ValueError(f"training.epochs must be positive, got {self.epochs}.")
        if self.learning_rate <= 0:
            raise ValueError(f"training.learning_rate must be positive, got {self.learning_rate}.")
        if self.weight_decay < 0:
            raise ValueError(
                f"training.weight_decay must be non-negative, got {self.weight_decay}."
            )
        if self.scheduler not in VALID_SCHEDULERS:
            raise ValueError(
                f"Unknown training.scheduler '{self.scheduler}'. "
                f"Expected one of {sorted(VALID_SCHEDULERS)}."
            )
        if self.early_stop_patience is not None and self.early_stop_patience <= 0:
            raise ValueError(
                "training.early_stop_patience must be positive or None, "
                f"got {self.early_stop_patience}."
            )
        if self.class_weight_power < 0:
            raise ValueError(
                f"training.class_weight_power must be non-negative, got {self.class_weight_power}."
            )


@dataclass
class TrainingJobConfig:
    """Combined dataset + model + training configuration."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @property
    def run_artifacts_dir(self) -> Path:
        return self.dataset.paths.artifacts_path / "runs" / self.experiment.run_name

    def to_dict(self) -> dict[str, Any]:
        return convert_tuples_to_lists(asdict(self))


def load_training_config(
    path: str | Path,
    dataset_config_override: str | Path | None = None,
) -> TrainingJobConfig:
    """Load a training stage YAML config along with its referenced dataset config."""
    raw = load_yaml_mapping(path)
    validate_allowed_keys(
        raw,
        {"dataset_config", "experiment", "model", "training"},
        f"training config '{path}'",
    )
    dataset_cfg = resolve_dataset_config(raw, path, dataset_config_override)
    return TrainingJobConfig(
        dataset=dataset_cfg,
        experiment=build_section(ExperimentConfig, raw.get("experiment"), "experiment"),
        model=build_section(ModelConfig, raw.get("model"), "model"),
        training=build_section(TrainingConfig, raw.get("training"), "training"),
    )


def save_training_config(config: TrainingJobConfig, path: str | Path) -> Path:
    """Save a training config snapshot to YAML."""
    return save_yaml_mapping(config.to_dict(), path)
