"""Plotting helpers for RECS target analysis."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes


def plot_target_distribution(
    target: pd.Series, ax: Axes, *, log_scale: bool = False
) -> Axes:
    """Plot an annual energy-use histogram on linear or log1p scale.

    Parameters
    ----------
    target : pandas.Series
        Non-negative target values in million Btu. Missing values are ignored.
    ax : matplotlib.axes.Axes
        Axes on which to draw the histogram.
    log_scale : bool, default=False
        If true, histogram ``log1p(target)`` instead of the original values.

    Returns
    -------
    matplotlib.axes.Axes
        The supplied axes.

    Raises
    ------
    TypeError
        If ``target`` is not a pandas Series.
    ValueError
        If no numeric, finite observations remain or any value is negative.
    """
    if not isinstance(target, pd.Series):
        raise TypeError("target must be a pandas Series")

    try:
        numeric_target = pd.to_numeric(target, errors="raise").dropna()
    except (TypeError, ValueError) as error:
        raise ValueError("target must contain numeric values") from error

    values = numeric_target.to_numpy(dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("target must contain finite observations")
    if (values < 0).any():
        raise ValueError("target values must be non-negative")

    plotted_values = np.log1p(values) if log_scale else values
    ax.hist(plotted_values, bins="auto")
    ax.set_xlabel(
        "log1p annual energy use (million Btu)"
        if log_scale
        else "Annual energy use (million Btu)"
    )
    ax.set_ylabel("Households")
    return ax
