# Predicting US household energy consumption (RECS 2020)

D100/D400 combined project: predicting annual household energy consumption
(`TOTALBTU`) from RECS 2020.

## Overview

How accurately can household energy consumption be predicted from household
and housing characteristics? This project uses public microdata from the
US Energy Information Administration's 2020 Residential Energy Consumption
Survey (RECS), covering about 18,500 US households. The target is annual total
energy use, measured in million BTU. A generalized linear model (GLM) and a
LightGBM model are tuned using Tweedie deviance; the tuned LightGBM model
achieves a test mean absolute error of about 19.7 million BTU. See the project
report for the detailed methodology and findings.

## Requirements

Install [Pixi](https://pixi.sh/latest/installation/). The environment supports
`win-64`, `osx-arm64`, `osx-64`, and `linux-64`.

## Setup

Unzip the submission, open a terminal, and enter the project folder:

```sh
cd <project folder>
pixi install
```

`pixi install` creates the environment and installs `recs_energy` as an
editable package. Optionally install the pre-commit hooks:

```sh
pixi run install-hooks
```

## Data

The first EDA notebook run automatically downloads the RECS 2020 public-use
microdata to `data/raw/` and verifies its SHA-256 digest; no manual download
is needed. The same raw, unmodified data can be loaded with
`recs_energy.data.load_data()`.

Use `recs_energy.data.load_codebook()` to download and load the accompanying
codebook workbook for decoding categorical values.

If the CSV download is unavailable, download
[the RECS 2020 public-use CSV](https://www.eia.gov/consumption/residential/data/2020/csv/recs2020_public_v7.csv)
manually, place it at `data/raw/recs2020_public_v7.csv`, then run the notebook
or call `load_data()` again. The checksum is still verified.

## Reproducing the results

Run these steps in order; each depends on the output of the previous step.
Errors for missing prepared data or model artifacts indicate what to run first.

1. Start JupyterLab with `pixi run notebook`. Open
   [`notebooks/eda_cleaning.ipynb`](notebooks/eda_cleaning.ipynb), select the
   Python 3 kernel, and run all cells. This writes
   `data/processed/recs_2020_clean.parquet`.
2. Run `pixi run train` for cross-validated tuning of both model families.
   One run took about 2.4 minutes on a 13th Gen Intel Core i7-1365U; runtime
   varies by hardware.
   Training writes four `.joblib` pipelines and two cross-validation result
   CSVs to `models/`.
3. Open [`notebooks/model_evaluation.ipynb`](notebooks/model_evaluation.ipynb)
   in JupyterLab and run all cells. It reports test metrics and produces
   predicted-versus-actual plots, feature importance, and partial dependence.

## Tests and code quality

```sh
pixi run test  # pytest with coverage
pixi run lint  # pre-commit checks, including Ruff, Ruff format and mypy
```

## Repository structure

```text
src/recs_energy/
  data/                   Downloading, cleaning helpers, split and prepared-data loading
  preprocessing.py        Target preparation and feature screening
  plotting.py             Plotting helpers
  feature_engineering.py  Pipeline preprocessing
  modelling.py            Models and cross-validation
  model_training.py       Training and saved artifacts
  evaluation.py           Evaluation metrics
  paths.py                Project paths
notebooks/                EDA and model evaluation
tests/                    Automated tests
data/                     Downloaded and prepared data (contents not in git)
models/                   Generated models and tuning results (not in git)
```

## Key design choices

- The train/test split is deterministic, based on hashed household IDs and
  stratified by whether the target was imputed.
- Fitted preprocessing stays inside the scikit-learn pipelines to avoid leakage.
- The Tweedie variance power of 1.76 comes from the training-data
  mean–variance diagnostic.
- Tuning uses training data; the held-out test set is reserved for final
  evaluation, not training or tuning.

## AI use
