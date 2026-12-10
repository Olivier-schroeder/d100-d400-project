"""Evaluation metrics for the RECS energy models."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import mean_tweedie_deviance

from recs_energy.modelling import VARIANCE_POWER


def _as_arrays(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert and validate one-dimensional actual and predicted values."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Actual and predicted values must be one-dimensional")
    if actual.size == 0 or actual.size != predicted.size:
        raise ValueError(
            "Actual and predicted values must be nonempty and equal length"
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite")
    # Tweedie deviance requires positive predictions.
    if (predicted <= 0).any():
        raise ValueError("Predicted values must be positive")
    return actual, predicted


def lorenz_curve(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate cumulative household and energy shares ordered by prediction.

    Parameters
    ----------
    y_true : array-like
        Actual household energy use.
    y_pred : array-like
        Positive predicted household energy use, in the same row order.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Cumulative shares of households and their actual energy use, respectively.

    Raises
    ------
    ValueError
        If the inputs are invalid or actual energy use sums to zero.
    """
    actual, predicted = _as_arrays(y_true, y_pred)
    sorted_actual = actual[np.argsort(predicted)]
    total = sorted_actual.sum()
    if total == 0:
        raise ValueError("Actual energy use must not sum to zero")
    # The curve bows further below the diagonal the better the model ranks
    # low- and high-use households.
    cumulative_energy = np.concatenate(([0.0], np.cumsum(sorted_actual) / total))
    cumulative_households = np.linspace(0, 1, len(actual) + 1)
    return cumulative_households, cumulative_energy


def gini(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Measure ranking ability: zero means none, and higher means better.

    This measures ordering only, not prediction levels, so bias is reported
    separately.

    Parameters
    ----------
    y_true : array-like
        Actual household energy use.
    y_pred : array-like
        Positive predicted household energy use, in the same row order.

    Returns
    -------
    float
        Gini coefficient of actual energy use ordered by prediction.
    """
    cumulative_households, cumulative_energy = lorenz_curve(y_true, y_pred)
    return float(1 - 2 * np.trapezoid(cumulative_energy, cumulative_households))


def evaluate_predictions(y_true: ArrayLike, y_pred: ArrayLike) -> pd.Series:
    """Evaluate predictions with error, deviance, and ranking metrics.

    Parameters
    ----------
    y_true : array-like
        Actual household energy use, in million BTU.
    y_pred : array-like
        Positive predicted household energy use, in the same row order.

    Returns
    -------
    pandas.Series
        ``bias`` is mean prediction minus mean actual (positive indicates
        over-prediction); ``mae`` and ``rmse`` are errors in million BTU;
        ``deviance`` is the mean Tweedie deviance; and ``gini`` measures
        ranking ability.
    """
    actual, predicted = _as_arrays(y_true, y_pred)
    errors = predicted - actual
    return pd.Series(
        {
            "bias": float(predicted.mean() - actual.mean()),
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            # Same deviance as the tuning scorer, so validation and test
            # scores are comparable.
            "deviance": mean_tweedie_deviance(actual, predicted, power=VARIANCE_POWER),
            "gini": gini(actual, predicted),
        }
    )
