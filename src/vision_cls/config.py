"""Typed, problem-agnostic configuration dataclasses and YAML serialization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_SPLIT_STRATEGIES = {"group", "stratified"}
VALID_SCHEDULERS = {"cosine", "onecycle"}
VALID_TRENDS = {"decreasing", "increasing"}


@dataclass
class ExperimentConfig:
    """High-level experiment identity and random seed."""

    run_name: str = "baseline"
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.run_name or not self.run_name.strip():
            raise ValueError("experiment.run_name must be a non-empty string.")
        if self.seed < 0:
            raise ValueError(f"experiment.seed must be non-negative, got {self.seed}.")


@dataclass
class PathsConfig:
    """Local filesystem layout for datasets, outputs, and optional backups."""

    data_dir: str = "data"
    manifest_file: str = "manifest.csv"
    images_dir: str = "img"
    artifacts_dir: str = "artifacts"
    backup_dir: str | None = None

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def manifest_path(self) -> Path:
        return self.data_path / self.manifest_file

    @property
    def images_path(self) -> Path:
        return self.data_path / self.images_dir

    @property
    def artifacts_path(self) -> Path:
        return Path(self.artifacts_dir)

    @property
    def backup_path(self) -> Path | None:
        return Path(self.backup_dir) if self.backup_dir is not None else None


@dataclass
class DataConfig:
    """Dataset schema, expected class vocabulary, and target image geometry."""

    # Optional expected class list (used in EDA to detect missing classes).
    # When None, classes are discovered directly from the manifest.
    classes: list[str] | None = None
    # Classes to exclude manually during pre-training preprocessing.
    excluded_labels: list[str] = field(default_factory=list)
    # Target image dimensions as (width, height).
    input_size: tuple[int, int] = (36, 64)
    in_channels: int = 1
    normalize_labels_upper: bool = True
    # Valid image extensions to index in the local images directory.
    image_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg")

    # Manifest column names (overridable per dataset).
    id_col: str = "sample_id"
    path_col: str = "path"
    label_col: str = "label"
    group_col: str | None = None
    type_col: str | None = None

    def __post_init__(self) -> None:
        if len(self.input_size) != 2:
            raise ValueError(
                f"data.input_size must have exactly 2 elements (width, height), got {self.input_size}."
            )
        w, h = int(self.input_size[0]), int(self.input_size[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"data.input_size dimensions must be positive, got ({w}, {h}).")
        self.input_size = (w, h)

        if self.in_channels <= 0:
            raise ValueError(f"data.in_channels must be positive, got {self.in_channels}.")

        self.image_extensions = tuple(
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in self.image_extensions
        )
        if not self.image_extensions:
            raise ValueError("data.image_extensions must contain at least one extension.")

        normalize = (lambda s: s.strip().upper()) if self.normalize_labels_upper else str.strip
        self.excluded_labels = [normalize(str(label)) for label in self.excluded_labels]

        if self.classes is not None:
            self.classes = [normalize(str(cls)) for cls in self.classes]
            if len(self.classes) == 0:
                raise ValueError("data.classes cannot be empty when explicitly provided.")
            if len(set(self.classes)) != len(self.classes):
                raise ValueError("data.classes must not contain duplicate class names.")

    @property
    def input_w(self) -> int:
        return self.input_size[0]

    @property
    def input_h(self) -> int:
        return self.input_size[1]

    @property
    def num_classes(self) -> int | None:
        return len(self.classes) if self.classes is not None else None


@dataclass
class EdaConfig:
    """Raw-data exploratory analysis and diagnostic plot settings."""

    # Flag classes with fewer than this many raw samples as scarce candidates for exclusion.
    min_samples_threshold: int | None = None
    # Optional manifest columns recording original image width and height before any resizing.
    orig_w_col: str | None = None
    orig_h_col: str | None = None
    # Optional expected width/height aspect ratio and relative tolerance (e.g. 0.5625, 0.05).
    expected_aspect_ratio: float | None = None
    aspect_ratio_tol: float = 0.05
    # Optional numeric column analyzed via quantiles and used for extreme-example grids.
    size_feature_col: str | None = None
    # Optional sequence/order column for per-group Spearman monotonicity checks.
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
class ModelConfig:
    """Neural network architecture settings (validated against the model registry at build time)."""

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
class Config:
    """Top-level configuration container for the entire pipeline."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eda: EdaConfig = field(default_factory=EdaConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        if self.split.strategy == "group" and not self.data.group_col:
            raise ValueError("split.strategy='group' requires data.group_col to be set.")

    @property
    def run_artifacts_dir(self) -> Path:
        """Directory for artifacts produced by the current experiment run."""
        return self.paths.artifacts_path / self.experiment.run_name

    @property
    def eda_artifacts_dir(self) -> Path:
        """Directory for raw-data EDA reports and figures."""
        return self.paths.artifacts_path / "eda"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the configuration tree to YAML-safe plain Python primitives."""
        return _convert_tuples_to_lists(asdict(self))


def _convert_tuples_to_lists(obj: Any) -> Any:
    """Recursively convert tuples to lists so yaml.safe_dump produces clean standard YAML."""
    if isinstance(obj, tuple):
        return [_convert_tuples_to_lists(item) for item in obj]
    if isinstance(obj, list):
        return [_convert_tuples_to_lists(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _convert_tuples_to_lists(value) for key, value in obj.items()}
    return obj


def _build_section(cls: type, raw: dict[str, Any] | None, section_name: str) -> Any:
    """Instantiate a config dataclass section with explicit error reporting."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise TypeError(
            f"Config section '{section_name}' must be a mapping, got {type(raw).__name__}."
        )
    try:
        return cls(**raw)
    except TypeError as exc:
        raise ValueError(f"Invalid keys in config section '{section_name}': {exc}") from exc


def load_config(path: str | Path) -> Config:
    """Load and validate a pipeline Config from a YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if not isinstance(raw, dict):
        raise TypeError(f"Top-level config must be a YAML mapping, got {type(raw).__name__}.")

    expected_sections = {
        "experiment": ExperimentConfig,
        "paths": PathsConfig,
        "data": DataConfig,
        "eda": EdaConfig,
        "split": SplitConfig,
        "model": ModelConfig,
        "training": TrainingConfig,
        "evaluation": EvaluationConfig,
    }
    unknown_sections = set(raw) - set(expected_sections)
    if unknown_sections:
        raise ValueError(f"Unknown top-level config sections: {sorted(unknown_sections)}")

    kwargs = {
        name: _build_section(cls, raw.get(name), name)
        for name, cls in expected_sections.items()
    }
    return Config(**kwargs)


def save_config(config: Config, path: str | Path) -> Path:
    """Write a Config snapshot to a YAML file for experiment reproducibility."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False)
    return out_path
