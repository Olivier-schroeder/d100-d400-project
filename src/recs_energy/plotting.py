"""Plotting helpers for RECS target analysis."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes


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
