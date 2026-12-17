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
   `data/processed/recs_2020_clean.parquet` and the target-distribution
   figure to `reports/figures/`.
2. Run `pixi run train` for cross-validated tuning of both model families.
   One run took about 2.4 minutes on a 13th Gen Intel Core i7-1365U; runtime
   varies by hardware.
   Training writes four `.joblib` pipelines and two cross-validation result
   CSVs to `models/`.
3. Open [`notebooks/model_evaluation.ipynb`](notebooks/model_evaluation.ipynb)
   in JupyterLab and run all cells. It reports test metrics and produces
   predicted-versus-actual plots, feature importance, and partial dependence.
   The figures used in the report are saved to `reports/figures/`.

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
reports/figures/          Report figures saved by the notebooks (not in git)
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

I used two AI tools: Claude Code (Anthropic) and GitHub Copilot in VS Code.

- **Claude Code** acted as a tutor, planner and reviewer:
  - **Before the analysis:** summarised the course materials into a checklist of
    coding conventions; profiled candidate datasets to check the feasibility of
    RECS 2020; looked up the data URLs and checksums.
  - **Setup:** wrote the initial environment and tooling configuration
    (`pixi.toml`, `pyproject.toml`, `.pre-commit-config.yaml`, `.gitattributes`).
  - **Planning:** broke each phase into steps and proposed module structures
    and test ideas. For analytical choices (cleaning rules, train/test split,
    loss function, tuning grids) it laid out options and trade-offs; I made
    the decisions.
  - **Review and explanation:** after each step it reviewed my code and
    reported issues, which I fixed myself. It explained error messages,
    library behaviour and concepts, and explained my finished code back to me
    to check my understanding.
  - **README:** reviewed this README for accuracy and drafted parts of it,
    including the description of the report figures and a first version of
    this statement.
  - **Anonymisation:** for blind grading, a short script it wrote removed the
    git remote and reworded the GitHub merge-commit messages in the submitted
    copy. Commit contents and dates are unchanged.
- **GitHub Copilot:**
  - **Completions:** short inline code completions while typing, most often
    in the unit tests.
  - **Commits:** on one early branch (`feature/eda-cleaning`) I asked Copilot
    chat to run the git commits. It added `Co-authored-by: Copilot` lines,
    which I removed; it did not edit code.

I wrote the data-loading, cleaning, feature-engineering, modelling and
evaluation code, the tests and the notebooks myself, step by step, as the
commit history shows. The EDA questions, the analytical decisions, the
interpretation of results and the report are my own. Every number and figure
in the report is produced by code committed in this repository.
