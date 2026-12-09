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
    ("log_scale", "values"),
    [
        (False, [0.0, 1.0, 3.0]),
        (True, [1.0, 3.0, 10.0]),
    ],
)
def test_plot_target_distribution_returns_labeled_axes(
    log_scale: bool, values: list[float]
) -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    result = plot_target_distribution(pd.Series(values), ax, log_scale=log_scale)

    assert isinstance(result, Axes)
    assert result is ax
    assert ax.get_xlabel() == "Annual energy use (million Btu)"
    assert ax.get_ylabel() == "Households"
    assert ax.get_xscale() == ("log" if log_scale else "linear")
    assert len(ax.patches) > 0


def test_log_plot_uses_original_values_with_geometric_bins() -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    plot_target_distribution(pd.Series([1.0, 10.0, 100.0]), ax, log_scale=True)

    bin_edges = [patch.get_x() for patch in ax.patches]
    assert bin_edges[0] == pytest.approx(1.0)
    assert bin_edges[1] / bin_edges[0] == pytest.approx(bin_edges[2] / bin_edges[1])


def test_log_plot_handles_identical_values() -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    plot_target_distribution(pd.Series([5.0, 5.0]), ax, log_scale=True)

    assert ax.get_xscale() == "log"
    assert sum(patch.get_height() for patch in ax.patches) == 2


@pytest.mark.parametrize(
    ("target", "log_scale", "error", "message"),
    [
        ([-1.0, 2.0], False, TypeError, "pandas Series"),
        (pd.Series([-1.0, 2.0]), False, ValueError, "non-negative"),
        (pd.Series([0.0, 2.0]), True, ValueError, "positive"),
        (pd.Series([-1.0, 2.0]), True, ValueError, "positive"),
        (pd.Series(["not numeric"]), False, ValueError, "numeric"),
        (pd.Series([float("inf")]), False, ValueError, "finite"),
        (pd.Series([None, float("nan")]), False, ValueError, "finite"),
    ],
)
def test_plot_target_distribution_rejects_bad_input(
    target: object, log_scale: bool, error: type[Exception], message: str
) -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    with pytest.raises(error, match=message):
        plot_target_distribution(cast(pd.Series, target), ax, log_scale=log_scale)
