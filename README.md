# Low-Resolution License Plate Character Classification (`lowres-plate-char-classification`)

Single-character optical character recognition (OCR) classifier for single-line vehicle license plates captured in heavily degraded, low-resolution video footage (e.g., H.264 compression artifacts from dashcams and CCTV cameras).

## Overview

Each input sample is a single character crop spanning from the top edge to the bottom edge of the license plate at a fixed **9:16 aspect ratio** (`width:height`). Because vertical bounds are preserved, vertical pixel positioning carries strong discriminative spatial cues (e.g., `Y` concentrates near the center, while `T` and `P` concentrate near the top).

This repository is being incrementally refactored from an exploratory Google Colab prototype (`lowres_plate_char_classification.py`) into a modular, maintainable Python package using **Keras**.

## Design Philosophy

- **Problem-agnostic package (`src/vision_cls/`):** Core utilities, configuration schemas, EDA, preprocessing, training, and evaluation avoid hardcoding license-plate assumptions so the package can be reused across other image classification projects.
- **Single-responsibility configs (`configs/`):** Shared dataset/path definitions live in `configs/dataset.yaml`, stage configs live in dedicated YAML files (`eda.yaml`, `preprocessing.yaml`, `evaluation.yaml`), and `configs/training/` holds experiment-specific training YAMLs (`baseline.yaml`, etc.).
- **Lean base dependencies + heavy training stack isolated:** `pyproject.toml` holds common lightweight packages (`numpy`, `pandas`, `scikit-learn`, `opencv-python`, `Pillow`, `matplotlib`, `PyYAML`) for offline EDA, preprocessing, and evaluation. Heavy deep-learning packages (`keras`, `tensorflow`) live separately in `src/vision_cls/training/requirements.txt`.
- **Strict stage separation:** Raw-data validation & EDA, pre-training preprocessing & normalization, model training, and evaluation are isolated into independent stages communicating through artifacts.

## Dataset & Active Classes

- **Data location:** Local files under `data/` (`data/manifest.csv` and `data/img/`).
- **Input format:** 1-channel grayscale crops resized during preprocessing to `36×64` (small) or `45×80` (large).
- **Expected vocabulary (36):** `A–Z` and `0–9`.
- **Missing / scarce classes:** Raw EDA identifies classes with zero samples (e.g., `M`) and classes below a configurable threshold (e.g., `Z`, `K`, `X`, `W`, `L`), which are excluded manually during preprocessing (`configs/preprocessing.yaml`) so the model trains only on active classes without needing logit masks.

## Installation

### 1. Base install (lightweight — offline EDA, preprocessing, and evaluation)

```bash
pip install -r requirements.txt
```

### 2. Training dependencies (only when training models, e.g. GPU/online environment)

```bash
pip install -r src/vision_cls/training/requirements.txt
```

For development tools (`pytest`, `ruff`):

```bash
pip install -e ".[dev]"
```

## Quickstart — Raw Data EDA (Offline)

Place `manifest.csv` and the `img/` folder under `data/` (or update `configs/dataset.yaml`), then run:

```bash
python scripts/run_eda.py --config configs/eda.yaml
```

This runs read-only integrity checks and exploratory diagnostics without modifying raw data, saving `artifacts/eda/eda_report.json` and diagnostic plots to `artifacts/eda/`.

## Project Structure

> **Note:** This repository is currently mid-refactoring. Stage folders for preprocessing, training, and evaluation already contain their separated `config.py`, while their execution modules will be added in upcoming milestones.

```text
lowres-plate-char-classification/
├── configs/
│   ├── dataset.yaml                      # Shared local paths & dataset schema
│   ├── eda.yaml                          # Raw-data EDA settings
│   ├── preprocessing.yaml                # Exclusions, split & normalization settings
│   ├── evaluation.yaml                   # Metrics, quantile bands & expected confused pairs
│   └── training/
│       └── baseline.yaml                 # Experiment-specific model & training hyperparameters
├── data/                                 # Local raw manifest and images (gitignored)
├── artifacts/                            # EDA reports, plots, splits, checkpoints & metrics (gitignored)
├── scripts/
│   └── run_eda.py                        # CLI entrypoint for raw-data validation & EDA
├── src/
│   └── vision_cls/
│       ├── __init__.py
│       ├── config.py                     # Shared dataset/paths schema & YAML utilities
│       ├── utils/
│       │   ├── reproducibility.py        # Seeding, GPU detection, mixed precision & env summary
│       │   └── io.py                     # Directory, JSON, and optional backup helpers
│       ├── data/
│       │   ├── config.py                 # EDA config schema & loader
│       │   ├── raw_loader.py             # Read-only local manifest loading & image resolution
│       │   └── eda.py                    # Pure raw-data EDA metrics & integrity checks
│       ├── visualization/
│       │   └── eda_plots.py              # Diagnostic EDA figures saved to disk
│       ├── preprocessing/
│       │   └── config.py                 # Preprocessing/split/normalization config schema
│       ├── training/
│       │   ├── config.py                 # Model & training config schema
│       │   └── requirements.txt          # Heavy training-only packages (keras, tensorflow)
│       └── evaluation/
│           └── config.py                 # Evaluation config schema
├── tests/                                # Automated pytest suite (planned)
├── lowres_plate_char_classification.py   # Original monolithic Colab script (reference during migration)
├── pyproject.toml                        # Common lightweight dependencies & tool config
├── requirements.txt                      # Delegates to pyproject.toml via `-e .`
└── README.md
```

## Refactoring Progress

- [x] **Part 1 — Project Foundation:** Generic `vision_cls` package layout, lean common `pyproject.toml`, isolated training `requirements.txt`, separated per-stage configs, and core utilities.
- [x] **Part 2 — Raw Data Loading & EDA:** Read-only local manifest validation, image path resolution, missing/scarce class detection, image header & geometry inspection, group monotonicity analysis, EDA plots, and `scripts/run_eda.py`.
- [ ] **Part 3 — Preprocessing & Normalization (Pre-training):** Label cleanup & manual class exclusion, label-to-index encoding, group/stratified splits, deterministic resizing, train-only normalization stats & dataset preparation.
- [ ] **Part 4 — Models & Training (Keras):** Keras model builders, training pipeline, callbacks, optional class weighting & training CLI.
- [ ] **Part 5 — Evaluation, Error Analysis, Baselines & Tests:** Test metrics, degradation/quantile bands, confusion & error analysis, classical baselines (kNN/LogReg) & `pytest` test suite.
