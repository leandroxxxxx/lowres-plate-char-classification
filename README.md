# Low-Resolution License Plate Character Classification (`lowres-plate-char-classification`)

Single-character optical character recognition (OCR) classifier for single-line vehicle license plates captured in heavily degraded, low-resolution video footage (e.g., H.264 compression artifacts from dashcams and CCTV cameras).

## Overview

Each input sample is a single character crop spanning from the top edge to the bottom edge of the license plate at a fixed **9:16 aspect ratio** (`width:height`). Because vertical bounds are preserved, vertical pixel positioning carries strong discriminative spatial cues (e.g., `Y` concentrates near the center, while `T` and `P` concentrate near the top).

This repository is being incrementally refactored from an exploratory Google Colab prototype (`lowres_plate_char_classification.py`) into a modular, maintainable Python package.

## Design Philosophy

- **Problem-agnostic core (`src/plate_char_cls/`):** Core utilities, configuration schemas, data pipelines, models, training, and evaluation are designed to avoid hardcoding license-plate assumptions, making the codebase easy to reuse on other image classification tasks.
- **Configuration-driven experiments (`configs/`):** Domain-specific details (class vocabulary, excluded labels, input dimensions, channel count, manifest column names, split strategy, and expected confused pairs) live in YAML files rather than Python code.
- **Reproducible artifacts (`artifacts/`):** Checkpoints, split tables, normalization statistics, metrics, and configuration snapshots are stored per run.

## Dataset & Active Classes

- **Input format:** 1-channel grayscale crops resized to `36×64` (small) or `45×80` (large).
- **Fixed class vocabulary (36):** Indices `0–25` for `A–Z` and `26–35` for `0–9`, preserving output-head compatibility as rare classes receive more data.
- **Active classes (30):** 10 digits (`0–9`) and 20 letters.
- **Inactive / excluded classes (6):** `M` (zero samples in dataset) and `Z`, `K`, `X`, `W`, `L` (excluded due to severe sample scarcity; masked out with $-\infty$ logits during training and evaluation).
- **Random-guess baselines:** `1/30` (3.33%) overall, `1/10` (10.0%) for digits, and `1/20` (5.0%) for letters.

## Baseline Setup (`v1`)

- **Architecture:** ImageNet-pretrained `ResNet18` adapted for 1-channel grayscale input (first-layer RGB weights summed) with a 36-class linear head.
- **Data Splitting:** Supports both group-based splitting (`GroupShuffleSplit` by `group_id` to prevent frame-level leakage from the same vehicle) and crop-level stratified splitting (`70/15/15`).
- **Training:** Masked cross-entropy loss over active classes, `AdamW`, cosine or one-cycle LR scheduling, automatic mixed precision (AMP), early stopping, and optional inverse-frequency class weighting.
- **Diagnostics:** Overall and type-isolated (letters vs. digits) Top-1 / Top-3 / balanced accuracy, confusion matrices, cross-type confusion analysis (`O/0`, `I/1`, `B/8`, `S/5`), degradation-band breakdown (`orig_h` quantiles), and pixel-space kNN / Logistic Regression leakage baselines.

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

## Project Structure

> **Note:** This repository is currently mid-refactoring. Items marked *(planned)* will be added in upcoming milestones.

```text
lowres-plate-char-classification/
├── configs/
│   └── baseline.yaml                 # Problem-specific baseline experiment configuration
├── data/                             # Local raw & extracted dataset (gitignored)
├── artifacts/                        # Checkpoints, splits, metrics & figures (gitignored)
├── scripts/                          # CLI entrypoints for each pipeline stage (planned)
├── src/
│   └── plate_char_cls/
│       ├── __init__.py
│       ├── config.py                 # Typed, problem-agnostic YAML config loader & validator
│       ├── utils/
│       │   ├── reproducibility.py    # Seeding, device detection, AMP & environment summary
│       │   └── io.py                 # Directory, JSON, and optional backup helpers
│       ├── data/                     # Acquisition, manifest, labels, splits, dataset (planned)
│       ├── models/                   # Model registry, backbones & classical baselines (planned)
│       ├── training/                 # Losses, class weights & trainer loop (planned)
│       ├── evaluation/               # Metrics, quantile bands & error analysis (planned)
│       └── visualization/            # Plotting utilities (planned)
├── tests/                            # Automated pytest suite (planned)
├── lowres_plate_char_classification.py  # Original monolithic Colab script (reference during migration)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Refactoring Progress

- [x] **Part 1 — Project Foundation:** Packaging (`pyproject.toml`, `requirements.txt`), `.gitignore`, typed problem-agnostic configuration (`config.py`, `configs/baseline.yaml`), reproducibility & I/O utilities.
- [ ] **Part 2 — Data Pipeline:** Acquisition, manifest validation, label encoding, group/stratified splitting, preprocessing & PyTorch Dataset/DataLoaders.
- [ ] **Part 3 — Models & Training:** Model factory/ResNet18 grayscale adaptation, masked loss, class weights, trainer loop & training CLI.
- [ ] **Part 4 — Evaluation & Visualization:** Metrics, confusion matrices, quantile-band analysis, error analysis & plotting.
- [ ] **Part 5 — Baselines & Tests:** Pixel-space kNN/LogReg baselines, leakage diagnostics & `pytest` test suite.
