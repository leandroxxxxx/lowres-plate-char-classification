# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 — Raw Dataset Exploratory Data Analysis (EDA)
#
# Read-only presentation notebook backed by `vision_cls.visualization.eda_report`.
# Paired with `notebooks/01_eda.ipynb` via Jupytext (`py:percent`).

# %% [markdown]
# ## 1. Setup & Load EDA Session

# %%
from vision_cls.visualization.eda_report import (
    run_eda_session,
    show_class_section,
    show_extremes_section,
    show_geometry_section,
    show_manifest_section,
    show_monotonicity_section,
)

session = run_eda_session("configs/eda.yaml")

# %% [markdown]
# ## 2. Raw Manifest & Local Images

# %%
show_manifest_section(session)

# %% [markdown]
# ## 3. Class Distribution, Missing & Scarce Classes

# %%
show_class_section(session)

# %% [markdown]
# ## 4. Image Headers, Aspect Ratio & Size Distribution

# %%
show_geometry_section(session)

# %% [markdown]
# ## 5. Visual Inspection — Extreme Examples per Class

# %%
show_extremes_section(session)

# %% [markdown]
# ## 6. Group Monotonicity Check

# %%
show_monotonicity_section(session)
