"""Model pipelines for the GLM and LGBM."""

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from glum import (
    ExponentialDispersionModel,
    GeneralizedLinearRegressor,
    TweedieDistribution,
)
from lightgbm import LGBMRegressor
from sklearn.metrics import make_scorer, mean_tweedie_deviance
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from recs_energy.feature_engineering import (
    build_glm_preprocessor,
    build_lgbm_preprocessor,
)

# Shared random seed for reproducible model fitting and cross-validation.
RANDOM_STATE = 42
# Estimated by the training-row mean-variance diagnostic in eda_cleaning.ipynb.
VARIANCE_POWER = 1.76
# Default GLM family uses the variance power estimated by that diagnostic.
DEFAULT_GLM_FAMILY = TweedieDistribution(VARIANCE_POWER)
# Five folds provide the project's standard cross-validation comparison.
CV_FOLDS = 5


def build_glm_pipeline(
    family: str | ExponentialDispersionModel = DEFAULT_GLM_FAMILY,
    alpha: float = 1e-3,
    l1_ratio: float = 0.0,
) -> Pipeline:
    """Build a GLM pipeline with the RECS feature preprocessor.

    Parameters
    ----------
    family : str or ExponentialDispersionModel, default=TweedieDistribution
        Distribution family used by the generalized linear model.
    alpha : float, default=1e-3
        Regularization strength. It must remain positive because redundant
        features make the design matrix collinear.
    l1_ratio : float, default=0.0
        The L1 share of the elastic-net penalty.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A pipeline with feature preprocessing followed by the GLM.
    """
    model = GeneralizedLinearRegressor(
        family=family,
        alpha=alpha,
        l1_ratio=l1_ratio,
    )
    return Pipeline(
        [
            ("preprocess", build_glm_preprocessor()),
            ("model", model),
        ]
    )


def build_lgbm_pipeline(objective: str = "tweedie") -> Pipeline:
    """Build an LGBM pipeline with the RECS feature preprocessor.

    Parameters
    ----------
    objective : str, default="tweedie"
        LightGBM objective, such as ``"tweedie"`` or ``"gamma"``.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A pipeline with feature preprocessing followed by the LGBM regressor.
    """
    model = LGBMRegressor(
        objective=objective,
        # LightGBM ignores this parameter when objective="gamma".
        tweedie_variance_power=VARIANCE_POWER,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    return Pipeline(
        [
            ("preprocess", build_lgbm_preprocessor()),
            ("model", model),
        ]
    )


def tune_pipeline(
    pipeline: Pipeline,
    param_grid: Mapping[str, Sequence[Any]],
    X: pd.DataFrame,
    y: pd.Series,
) -> GridSearchCV:
    """Tune a model pipeline with fixed Tweedie scoring and shuffled folds.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        The estimator pipeline to tune.
    param_grid : dict
        Grid of pipeline parameters to evaluate.
    X : pandas.DataFrame
        Training features.
    y : pandas.Series
        Positive training targets.

    Returns
    -------
    sklearn.model_selection.GridSearchCV
        The fitted cross-validation search.
    """
    # A fixed scorer keeps families and model types on the same comparison scale.
    scorer = make_scorer(
        mean_tweedie_deviance,
        power=VARIANCE_POWER,
        greater_is_better=False,
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipeline,
        dict(param_grid),
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    return search
