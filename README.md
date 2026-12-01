# Low-Resolution License Plate Character Classification (`lowres-plate-char-classification`)

Single-character optical character recognition (OCR) classifier for single-line vehicle license plates captured in heavily degraded, low-resolution video footage (e.g., H.264 compression artifacts from dashcams and CCTV cameras).

## Overview

Each input sample is a single character crop spanning from the top edge to the bottom edge of the license plate at a fixed **9:16 aspect ratio** (`width:height`). Because vertical bounds are preserved, vertical pixel positioning carries strong discriminative spatial cues (e.g., `Y` concentrates near the center, while `T` and `P` concentrate near the top).

This repository is being incrementally refactored from an exploratory Google Colab prototype (`lowres_plate_char_classification.py`) into a modular, maintainable Python package using **Keras**.

## Design Philosophy

- **Problem-agnostic package (`src/vision_cls/`):** Core utilities, configuration schemas, EDA, preprocessing, models, training, and evaluation avoid hardcoding license-plate assumptions so the package can be reused across other image classification projects.
- **Configuration-driven experiments (`configs/`):** Domain-specific details (expected class vocabulary, classes to exclude, input dimensions, channel count, manifest column names, split strategy, and expected confused pairs) live in YAML files rather than Python code.
- **Strict stage separation:** Raw-data validation & EDA, pre-training preprocessing & normalization, model training, and evaluation are isolated into independent stages.
- **Reproducible artifacts (`artifacts/`):** EDA reports, plots, split tables, normalization stats, checkpoints, and metrics are stored cleanly under `artifacts/`.

## Dataset & Active Classes

- **Data location:** Local files under `data/` (`data/manifest.csv` and `data/img/`).
- **Input format:** 1-channel grayscale crops resized during preprocessing to `36×64` (small) or `45×80` (large).
- **Expected vocabulary (36):** `A–Z` and `0–9`.
- **Missing / scarce classes:** Raw EDA automatically identifies classes with zero samples (e.g., `M`) and classes below a configurable sample threshold (e.g., `Z`, `K`, `X`, `W`, `L`), which are excluded manually during the preprocessing stage so the classifier trains only on active classes without needing logit masks.

## Installation

Create and activate a virtual environment, then install the package and its dependencies:

```bash
pip install -r requirements.txt
```

For development tools (`pytest`, `ruff`):

```bash
pip install -e ".[dev]"
```

> `pyproject.toml` is the single source of truth for dependencies; `requirements.txt` delegates to it via `-e .`.

## Quickstart — Raw Data EDA

Place `manifest.csv` and the `img/` folder under `data/` (or adjust `paths` in `configs/baseline.yaml`), then run:

```bash
python scripts/run_eda.py --config configs/baseline.yaml
```

This runs read-only integrity checks and exploratory diagnostics without modifying the raw data, saving `artifacts/eda/eda_report.json` and diagnostic plots to `artifacts/eda/`.

## Project Structure

> **Note:** This repository is currently mid-refactoring. Items marked *(planned)* will be added in upcoming milestones.

```text
lowres-plate-char-classification/
├── configs/
│   └── baseline.yaml                 # Problem-specific baseline configuration
├── data/                             # Local raw manifest and images (gitignored)
├── artifacts/                        # EDA reports, plots, splits, checkpoints & metrics (gitignored)
├── scripts/
│   └── run_eda.py                    # CLI entrypoint for raw-data validation & EDA
├── src/
│   └── vision_cls/
│       ├── __init__.py
│       ├── config.py                 # Typed, problem-agnostic YAML config loader & validator
│       ├── utils/
│       │   ├── reproducibility.py    # Seeding, GPU detection, mixed precision & env summary
│       │   └── io.py                 # Directory, JSON, and optional backup helpers
│       ├── data/
│       │   ├── raw_loader.py         # Read-only local manifest loading & image path resolution
│       │   └── eda.py                # Pure raw-data EDA metrics & integrity checks
│       ├── visualization/
│       │   └── eda_plots.py          # Diagnostic EDA figures saved to disk
│       ├── preprocessing/            # Filtering, splitting, resizing & normalization (planned)
│       ├── models/                   # Keras model builders & classical baselines (planned)
│       ├── training/                 # Training loop, callbacks & class weights (planned)
│       └── evaluation/               # Metrics, confusion matrices & error analysis (planned)
├── tests/                            # Automated pytest suite (planned)
├── lowres_plate_char_classification.py  # Original monolithic Colab script (reference during migration)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Refactoring Progress

- [x] **Part 1 — Project Foundation:** Generic `vision_cls` package layout (`pyproject.toml`, `requirements.txt`), `.gitignore`, typed problem-agnostic YAML config (`config.py`, `configs/baseline.yaml`), Keras reproducibility & I/O utilities.
- [x] **Part 2 — Raw Data Loading & EDA:** Read-only local manifest validation, image path resolution, missing/scarce class detection, image header & geometry inspection, group monotonicity analysis, EDA plots, and `scripts/run_eda.py`.
- [ ] **Part 3 — Preprocessing & Normalization (Pre-training):** Label cleanup & manual class exclusion, label-to-index encoding, group/stratified splits, deterministic resizing, train-only normalization stats & dataset preparation.
- [ ] **Part 4 — Models & Training (Keras):** Keras model builders, training pipeline, callbacks, optional class weighting & training CLI.
- [ ] **Part 5 — Evaluation, Error Analysis, Baselines & Tests:** Test metrics, degradation/quantile bands, confusion & error analysis, classical baselines (kNN/LogReg) & `pytest` test suite.
