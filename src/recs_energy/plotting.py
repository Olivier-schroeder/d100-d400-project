"""Plotting helpers for RECS target analysis."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import ArrayLike


def _validated_values(values: pd.Series, *, name: str, log_scale: bool) -> pd.Series:
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series")

    try:
        numeric_values = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric values") from error

    observations = numeric_values.dropna().to_numpy(dtype=float)
    if observations.size == 0 or not np.isfinite(observations).all():
        raise ValueError(f"{name} must contain finite observations")
    if log_scale and (observations <= 0).any():
        raise ValueError(f"{name} values must be positive for a logarithmic axis")
    if not log_scale and (observations < 0).any():
        raise ValueError(f"{name} values must be non-negative")
    return numeric_values


def _bin_edges(values: np.ndarray, log_scale: bool) -> np.ndarray:
    if not log_scale:
        return np.histogram_bin_edges(values, bins="auto")

    lower, upper = float(values.min()), float(values.max())
    if lower == upper:
        lower /= np.sqrt(10)
        upper *= np.sqrt(10)
    return np.geomspace(lower, upper, num=51)


def plot_target_distribution(
    target: pd.Series, ax: Axes, *, log_scale: bool = False
) -> Axes:
    """Plot annual energy use with a linear or logarithmic x-axis.

    Parameters
    ----------
    target : pandas.Series
        Non-negative target values in million Btu. Missing values are ignored.
    ax : matplotlib.axes.Axes
        Axes on which to draw the histogram.
    log_scale : bool, default=False
        If true, use the original values with a logarithmic x-axis and
        geometrically spaced bins. Values must be positive in this mode.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axes.

    Raises
    ------
    TypeError
        If ``target`` is not a pandas Series.
    ValueError
        If no numeric, finite observations remain, or values are negative
        (linear mode) or non-positive (logarithmic mode).
    """
    numeric_target = _validated_values(target, name="target", log_scale=log_scale)
    values = numeric_target.dropna().to_numpy(dtype=float)
    ax.hist(values, bins=_bin_edges(values, log_scale))
    ax.set_xscale("log" if log_scale else "linear")
    ax.set_xlabel("Annual energy use (million Btu)")
    ax.set_ylabel("Households")
    return ax


def plot_grouped_distribution(
    values: pd.Series,
    groups: pd.Series,
    ax: Axes,
    *,
    xlabel: str,
    log_scale: bool = False,
) -> Axes:
    """Overlay density histograms of numeric values for each group.

    Parameters
    ----------
    values : pandas.Series
        Numeric observations. Missing values are ignored.
    groups : pandas.Series
        Group labels aligned to ``values`` by index. Missing labels are ignored.
    ax : matplotlib.axes.Axes
        Axes on which to draw the histograms.
    xlabel : str
        Label for the x-axis.
    log_scale : bool, default=False
        If true, use the original values with a logarithmic x-axis and
        geometrically spaced bins. Values must be positive in this mode.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axes.

    Raises
    ------
    TypeError
        If ``values`` or ``groups`` is not a pandas Series.
    ValueError
        If the indices differ, fewer than two groups remain, or no valid
        numeric observations remain.
    """
    if not isinstance(values, pd.Series):
        raise TypeError("values must be a pandas Series")
    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a pandas Series")
    if not values.index.equals(groups.index):
        raise ValueError("values and groups must have the same index")

    nonmissing_groups = groups.notna()
    group_values = groups.loc[nonmissing_groups]
    numeric_values = _validated_values(
        values.loc[nonmissing_groups], name="values", log_scale=log_scale
    )
    valid_values = numeric_values.notna()
    numeric_values = numeric_values.loc[valid_values]
    group_values = group_values.loc[valid_values]
    observations = numeric_values.to_numpy(dtype=float)
    group_labels = sorted(
        pd.unique(group_values),
        key=lambda label: (type(label).__name__, str(label)),
    )
    if len(group_labels) < 2:
        raise ValueError("at least two groups must have valid observations")

    bin_edges = _bin_edges(observations, log_scale)
    ax.set_xscale("log" if log_scale else "linear")
    grouped_values = [
        numeric_values.loc[group_values.eq(label)].to_numpy(dtype=float)
        for label in group_labels
    ]
    ax.hist(
        grouped_values,
        bins=bin_edges,
        density=True,
        alpha=0.5,
        label=[str(label) for label in group_labels],
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(title="Group")
    return ax


def plot_predicted_vs_actual(
    y_true: pd.Series,
    y_pred: ArrayLike,
    ax: Axes,
    *,
    n_bins: int = 10,
    title: str | None = None,
) -> Axes:
    """Plot household predictions and binned means against actual energy use.

    Parameters
    ----------
    y_true : pandas.Series
        Actual annual energy use in million BTU.
    y_pred : array-like
        Predicted annual energy use, in the same order as ``y_true``.
        Pairs with a missing actual or prediction are ignored.
    ax : matplotlib.axes.Axes
        Axes on which to draw the plot.
    n_bins : int, default=10
        Number of prediction quantile bins; tied values may reduce this number.
    title : str, optional
        Title for the plot.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axes.

    Raises
    ------
    TypeError
        If ``y_true`` is not a pandas Series.
    ValueError
        If predictions are not one-dimensional, the input lengths differ,
        ``n_bins`` is not a positive integer, values are invalid for logarithmic
        axes, or no complete pairs remain.
    """
    if not isinstance(y_true, pd.Series):
        raise TypeError("y_true must be a pandas Series")
    predictions = np.asarray(y_pred)
    if predictions.ndim != 1:
        raise ValueError("y_pred must be one-dimensional")
    if len(y_true) != len(predictions):
        raise ValueError("y_true and y_pred must have the same length")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    actual = _validated_values(y_true, name="y_true", log_scale=True)
    predicted = _validated_values(
        pd.Series(predictions, index=y_true.index),
        name="y_pred",
        log_scale=True,
    )
    data = pd.DataFrame(
        {"actual": actual.to_numpy(), "predicted": predicted.to_numpy()}
    ).dropna()
    if data.empty:
        raise ValueError("y_true and y_pred must contain complete pairs")

    actual = data["actual"]
    predicted = data["predicted"]
    ax.scatter(actual, predicted, s=5, alpha=0.3, label="Households")
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    # Points above the line are over-predicted; points below are under-predicted.
    ax.plot(
        [low, high],
        [low, high],
        linestyle="--",
        color="black",
        label="Perfect prediction",
    )

    if predicted.nunique() == 1:
        binned = data.mean().to_frame().T
    else:
        bins = pd.qcut(predicted, q=n_bins, duplicates="drop")
        binned = data.groupby(bins, observed=True).mean()
    # Bins above the line indicate over-prediction; below indicates under-prediction.
    ax.plot(
        binned["actual"],
        binned["predicted"],
        marker="o",
        color="C1",
        label="Binned means",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual annual energy use (million BTU)")
    ax.set_ylabel("Predicted annual energy use (million BTU)")
    if title is not None:
        ax.set_title(title)
    ax.legend()
    return ax
