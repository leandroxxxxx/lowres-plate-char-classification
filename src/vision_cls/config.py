"""Shared dataset/paths configuration and YAML helpers used by all pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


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
class DataSchemaConfig:
    """Dataset column mapping, expected class list, and target image geometry."""

    # Optional expected class list (used in EDA to detect missing classes).
    # When None, classes are discovered directly from the manifest.
    classes: list[str] | None = None
    # Target image dimensions as (width, height).
    input_size: tuple[int, int] = (36, 64)
    in_channels: int = 1
    normalize_labels_upper: bool = True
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
class DatasetConfig:
    """Shared dataset configuration referenced by every pipeline stage."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataSchemaConfig = field(default_factory=DataSchemaConfig)

    def to_dict(self) -> dict[str, Any]:
        return convert_tuples_to_lists(asdict(self))


def convert_tuples_to_lists(obj: Any) -> Any:
    """Recursively convert tuples to lists so yaml.safe_dump produces standard YAML."""
    if isinstance(obj, tuple):
        return [convert_tuples_to_lists(item) for item in obj]
    if isinstance(obj, list):
        return [convert_tuples_to_lists(item) for item in obj]
    if isinstance(obj, dict):
        return {key: convert_tuples_to_lists(value) for key, value in obj.items()}
    return obj


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and ensure the root node is a dictionary."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Top-level YAML config must be a mapping, got {type(raw).__name__}.")
    return raw


def save_yaml_mapping(data: dict[str, Any], path: str | Path) -> Path:
    """Write a YAML-safe mapping to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(convert_tuples_to_lists(data), fh, sort_keys=False)
    return out_path


def build_section(cls: type, raw: dict[str, Any] | None, section_name: str) -> Any:
    """Instantiate a dataclass section with explicit error reporting on unknown keys."""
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


def validate_allowed_keys(raw: dict[str, Any], allowed: set[str], config_label: str) -> None:
    """Fail fast when a YAML file contains unrecognized top-level keys."""
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in {config_label}: {sorted(unknown)}")


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """Load and validate the shared dataset/paths YAML configuration."""
    raw = load_yaml_mapping(path)
    validate_allowed_keys(raw, {"paths", "data"}, f"dataset config '{path}'")
    return DatasetConfig(
        paths=build_section(PathsConfig, raw.get("paths"), "paths"),
        data=build_section(DataSchemaConfig, raw.get("data"), "data"),
    )


def resolve_dataset_config(
    raw_stage_yaml: dict[str, Any],
    stage_config_path: str | Path,
    dataset_config_override: str | Path | None = None,
) -> DatasetConfig:
    """Load the DatasetConfig referenced by a stage config (or CLI override)."""
    if dataset_config_override is not None:
        return load_dataset_config(dataset_config_override)

    ref = raw_stage_yaml.get("dataset_config")
    if ref is None:
        return DatasetConfig()

    ref_path = Path(ref)
    if ref_path.exists():
        return load_dataset_config(ref_path)

    # Also allow paths relative to the stage YAML file itself.
    relative_candidate = Path(stage_config_path).parent / ref_path
    if relative_candidate.exists():
        return load_dataset_config(relative_candidate)

    raise FileNotFoundError(
        f"Referenced dataset_config '{ref}' not found (checked '{ref_path}' and '{relative_candidate}')."
    )
