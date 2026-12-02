# Low-Resolution License Plate Character Classification (`lowres-plate-char-classification`)

Single-character optical character recognition (OCR) classifier for single-line vehicle license plates captured in heavily degraded, low-resolution video footage (e.g., H.264 compression artifacts from dashcams and CCTV cameras).

## Overview

Each input sample is a single character crop spanning from the top edge to the bottom edge of the license plate at a fixed **9:16 aspect ratio** (`width:height`). Because vertical bounds are preserved, vertical pixel positioning carries strong discriminative spatial cues (e.g., `Y` concentrates near the center, while `T` and `P` concentrate near the top).

This repository is being incrementally refactored from an exploratory Google Colab prototype (`lowres_plate_char_classification.py`) into a modular, maintainable Python package using **Keras**.

## Design Philosophy

- **Problem-agnostic package (`src/vision_cls/`):** Core utilities, configuration schemas, EDA, preprocessing, training, and evaluation avoid hardcoding license-plate assumptions so the package can be reused across other image classification projects.
- **Thin notebooks for visual stages (`notebooks/`):** Exploratory stages such as raw-data EDA and error analysis are presented in clean Jupyter notebooks that only import and invoke functions from `src/vision_cls/`, keeping reusable logic out of notebook cells. Official notebooks in `notebooks/` are version-controlled (preferably cleared of heavy outputs before committing), while throwaway experiments go in `notebooks/scratch/` (gitignored).
- **Single-responsibility configs (`configs/`):** Shared dataset/path definitions live in `configs/dataset.yaml`, stage configs live in dedicated YAML files (`eda.yaml`, `preprocessing.yaml`, `evaluation.yaml`), and `configs/training/` holds experiment-specific training YAMLs (`baseline.yaml`, etc.).
- **Lean base dependencies + heavy training stack isolated:** `pyproject.toml` holds common lightweight packages (`numpy`, `pandas`, `scikit-learn`, `opencv-python`, `Pillow`, `matplotlib`, `PyYAML`) for offline EDA, preprocessing, and evaluation. Heavy deep-learning packages (`keras`, `tensorflow`) live separately in `src/vision_cls/training/requirements.txt`.
- **Strict stage separation:** Raw-data validation & EDA, pre-training preprocessing & normalization, model training, and evaluation are isolated into independent stages.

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

For development tools (`pytest`, `ruff`, `jupytext`):

```bash
pip install -e ".[dev]"
```

## Quickstart — Raw Data EDA (Offline Notebook)

Place `manifest.csv` and the `img/` folder under `data/` (or update `configs/dataset.yaml`), then open and run either:

- [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) *(standard Jupyter notebook)*
- [notebooks/01_eda.py](notebooks/01_eda.py) *(paired Jupytext `py:percent` version — editable as plain Python and runnable interactively in VS Code / Jupyter)*

Each cell calls a single high-level function from `vision_cls.visualization.eda_report` to display tables and plots inline without modifying raw data.

> If you install `jupytext` (`pip install -e ".[dev]"`), you can keep both files synced with `jupytext --sync notebooks/01_eda.ipynb`.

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
├── notebooks/
│   ├── 01_eda.ipynb                      # Minimal presentation notebook calling eda_report
│   └── 01_eda.py                         # Paired Jupytext (py:percent) version of 01_eda.ipynb
├── data/                                 # Local raw manifest and images (gitignored)
├── artifacts/                            # Reusable stage outputs: splits, normalization, checkpoints (gitignored)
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
│       │   ├── eda_plots.py              # Inline diagnostic EDA figures (with optional save)
│       │   └── eda_report.py             # High-level notebook presentation helpers (1-line cells)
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
- [x] **Part 2 — Raw Data Loading & EDA:** Read-only local manifest validation, image path resolution, missing/scarce class detection, image header & geometry inspection, group monotonicity analysis, inline EDA plots, and thin `notebooks/01_eda.ipynb`.
- [ ] **Part 3 — Preprocessing & Normalization (Pre-training):** Label cleanup & manual class exclusion, label-to-index encoding, group/stratified splits, deterministic resizing, train-only normalization stats & dataset preparation.
- [ ] **Part 4 — Models & Training (Keras):** Keras model builders, training pipeline, callbacks, optional class weighting & training workflow.
- [ ] **Part 5 — Evaluation, Error Analysis, Baselines & Tests:** Test metrics, degradation/quantile bands, confusion & error analysis notebook, classical baselines (kNN/LogReg) & `pytest` test suite.
