"""Train and save the RECS GLM and LGBM models."""

from collections.abc import Sequence
from typing import Any

import joblib
import numpy as np
import pandas as pd
from glum import TweedieDistribution

from recs_energy.data import (
    NON_FEATURE_COLUMNS,
    TARGET,
    create_sample_split,
    load_prepared_data,
)
from recs_energy.modelling import (
    VARIANCE_POWER,
    build_glm_pipeline,
    build_lgbm_pipeline,
    tune_pipeline,
)
from recs_energy.paths import MODELS_DIR

# Compare the diagnostic Tweedie family against Gamma.
GLM_PARAM_GRID: dict[str, Sequence[Any]] = {
    "model__family": [TweedieDistribution(VARIANCE_POWER), "gamma"],
    # Keep every candidate positive because redundant features are collinear.
    "model__alpha": np.logspace(-6, -2, 5).tolist(),
    "model__l1_ratio": [0.0, 0.5, 1.0],
}

# Tune learning rate, tree complexity, leaf size, and boosting iterations.
LGBM_PARAM_GRID: dict[str, Sequence[Any]] = {
    "model__learning_rate": [0.01, 0.03],
    "model__num_leaves": [7, 15, 31],
    # Each household adds ~3 curvature; 50+ can bind beyond 20-row leaves.
    "model__min_child_weight": [1e-3, 50, 200],
    "model__n_estimators": [800, 1500],
}


def split_prepared_data(data: pd.DataFrame) -> pd.DataFrame:
    """Recompute and verify the prepared dataset's train/test split."""
    # Deterministic, so it matches the split used in the EDA notebook.
    split = create_sample_split(
        data.drop(columns="sample"),
        strata_column="target_imputed",
    )
    if not split["sample"].astype("string").equals(data["sample"].astype("string")):
        raise ValueError(
            "Recomputed sample assignments differ from the stored sample column"
        )
    return split


def _feature_columns(data: pd.DataFrame) -> list[str]:
    return [column for column in data.columns if column not in NON_FEATURE_COLUMNS]


def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return training features and their target values.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series]
        Training features and the corresponding target values.
    """
    data = split_prepared_data(load_prepared_data())
    feature_columns = _feature_columns(data)
    training_rows = data.loc[data["sample"] == "train"]
    return training_rows[feature_columns], training_rows[TARGET]


def load_test_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return test features, targets, and target-imputation indicators.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series, pandas.Series]
        Test features, corresponding target values, and imputation indicators.
    """
    data = split_prepared_data(load_prepared_data())
    feature_columns = _feature_columns(data)
    test_rows = data.loc[data["sample"] == "test"]
    return (
        test_rows[feature_columns],
        test_rows[TARGET],
        test_rows["target_imputed"],
    )


def _family_label(family: object) -> str:
    """Return a readable label for a GLM family from the tuning grid."""
    if isinstance(family, str):
        return family.lower()
    if isinstance(family, TweedieDistribution):
        return f"tweedie_{VARIANCE_POWER:g}"
    raise TypeError(f"Unsupported GLM family in search results: {family!r}")


def main() -> None:
    """Fit baselines, tune both model families, and save results."""
    X_train, y_train = load_training_data()

    glm_baseline = build_glm_pipeline()
    glm_baseline.fit(X_train, y_train)
    glm_search = tune_pipeline(glm_baseline, GLM_PARAM_GRID, X_train, y_train)

    winning_family = glm_search.best_params_["model__family"]
    # The distribution is a property of the target, not the model.
    lgbm_objective = (
        "gamma"
        if isinstance(winning_family, str) and winning_family.lower() == "gamma"
        else "tweedie"
    )

    lgbm_baseline = build_lgbm_pipeline(objective=lgbm_objective)
    lgbm_baseline.fit(X_train, y_train)
    lgbm_search = tune_pipeline(lgbm_baseline, LGBM_PARAM_GRID, X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(glm_baseline, MODELS_DIR / "glm_baseline.joblib")
    joblib.dump(glm_search.best_estimator_, MODELS_DIR / "glm_tuned.joblib")
    joblib.dump(lgbm_baseline, MODELS_DIR / "lgbm_baseline.joblib")
    joblib.dump(lgbm_search.best_estimator_, MODELS_DIR / "lgbm_tuned.joblib")

    glm_cv_results = pd.DataFrame(glm_search.cv_results_)
    glm_cv_results["param_model__family"] = glm_cv_results["param_model__family"].map(
        _family_label
    )
    glm_cv_results.to_csv(MODELS_DIR / "glm_cv_results.csv", index=False)

    lgbm_cv_results = pd.DataFrame(lgbm_search.cv_results_)
    lgbm_cv_results["target_family"] = _family_label(winning_family)
    lgbm_cv_results.to_csv(MODELS_DIR / "lgbm_cv_results.csv", index=False)

    glm_best_params = dict(glm_search.best_params_)
    glm_best_params["model__family"] = _family_label(glm_best_params["model__family"])
    print(f"GLM best parameters: {glm_best_params}")
    print(f"GLM best score: {glm_search.best_score_:.6f}")
    print(f"LGBM best parameters: {lgbm_search.best_params_}")
    print(f"LGBM best score: {lgbm_search.best_score_:.6f}")


if __name__ == "__main__":
    main()
