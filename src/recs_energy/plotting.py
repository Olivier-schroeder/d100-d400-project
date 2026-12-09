"""Plotting helpers for RECS target analysis."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes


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
    if not isinstance(target, pd.Series):
        raise TypeError("target must be a pandas Series")

    try:
        numeric_target = pd.to_numeric(target, errors="raise").dropna()
    except (TypeError, ValueError) as error:
        raise ValueError("target must contain numeric values") from error

    values = numeric_target.to_numpy(dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("target must contain finite observations")
    if log_scale and (values <= 0).any():
        raise ValueError("target values must be positive for a logarithmic axis")
    if not log_scale and (values < 0).any():
        raise ValueError("target values must be non-negative")

    if log_scale:
        lower, upper = float(values.min()), float(values.max())
        if lower == upper:
            lower /= np.sqrt(10)
            upper *= np.sqrt(10)
        bin_edges = np.geomspace(lower, upper, num=51)
        ax.hist(values, bins=bin_edges)
        ax.set_xscale("log")
    else:
        ax.hist(values, bins="auto")
        ax.set_xscale("linear")
    ax.set_xlabel("Annual energy use (million Btu)")
    ax.set_ylabel("Households")
    return ax
