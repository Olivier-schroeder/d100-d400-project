"""Tests for RECS plotting helpers."""

from typing import cast

import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from recs_energy.plotting import plot_target_distribution
from recs_energy.preprocessing import to_million_btu


def test_to_million_btu_converts_from_thousand_btu() -> None:
    result = to_million_btu(pd.Series([1_000.0, 2_500.0]))

    pd.testing.assert_series_equal(result, pd.Series([1.0, 2.5]))


@pytest.mark.parametrize(
    ("log_scale", "expected_xlabel"),
    [
        (False, "Annual energy use (million Btu)"),
        (True, "log1p annual energy use (million Btu)"),
    ],
)
def test_plot_target_distribution_returns_labeled_axes(
    log_scale: bool, expected_xlabel: str
) -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    result = plot_target_distribution(
        pd.Series([0.0, 1.0, 3.0]), ax, log_scale=log_scale
    )

    assert isinstance(result, Axes)
    assert result is ax
    assert ax.get_xlabel() == expected_xlabel
    assert ax.get_ylabel() == "Households"
    assert len(ax.patches) > 0


@pytest.mark.parametrize(
    ("target", "error", "message"),
    [
        ([-1.0, 2.0], TypeError, "pandas Series"),
        (pd.Series([-1.0, 2.0]), ValueError, "non-negative"),
        (pd.Series(["not numeric"]), ValueError, "numeric"),
        (pd.Series([float("inf")]), ValueError, "finite"),
        (pd.Series([None, float("nan")]), ValueError, "finite"),
    ],
)
def test_plot_target_distribution_rejects_bad_input(
    target: object, error: type[Exception], message: str
) -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    with pytest.raises(error, match=message):
        plot_target_distribution(cast(pd.Series, target), ax)
