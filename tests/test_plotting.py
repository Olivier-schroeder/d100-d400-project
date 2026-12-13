"""Tests for RECS plotting helpers."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from recs_energy.plotting import (
    plot_grouped_distribution,
    plot_predicted_vs_actual,
    plot_target_distribution,
)
from recs_energy.preprocessing import to_million_btu


def test_to_million_btu_converts_from_thousand_btu() -> None:
    result = to_million_btu(pd.Series([1_000.0, 2_500.0]))

    pd.testing.assert_series_equal(result, pd.Series([1.0, 2.5]))


def test_log_plot_uses_original_values_with_geometric_bins() -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    plot_target_distribution(pd.Series([1.0, 10.0, 100.0]), ax, log_scale=True)

    bin_edges = [patch.get_x() for patch in ax.patches]
    assert bin_edges[0] == pytest.approx(1.0)
    assert bin_edges[1] / bin_edges[0] == pytest.approx(bin_edges[2] / bin_edges[1])


@pytest.mark.parametrize(
    ("log_scale", "expected_scale"),
    [(False, "linear"), (True, "log")],
)
def test_plot_grouped_distribution_overlays_density_histograms(
    log_scale: bool, expected_scale: str
) -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    values = pd.Series([1.0, 2.0, 8.0, 10.0])
    groups = pd.Series(["Measured", "Measured", "Imputed", "Imputed"])

    result = plot_grouped_distribution(
        values, groups, ax, xlabel="Value", log_scale=log_scale
    )

    assert result is ax
    assert ax.get_xscale() == expected_scale
    assert ax.get_xlabel() == "Value"
    assert ax.get_ylabel() == "Density"
    assert tuple(text.get_text() for text in ax.get_legend().get_texts()) == (
        "Imputed",
        "Measured",
    )


def test_plot_grouped_distribution_requires_aligned_indices() -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    values = pd.Series([1.0, 2.0], index=[0, 1])
    groups = pd.Series(["a", "b"], index=[1, 2])

    with pytest.raises(ValueError, match="same index"):
        plot_grouped_distribution(values, groups, ax, xlabel="Value")


def test_plot_target_distribution_rejects_negative_values() -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    with pytest.raises(ValueError, match="non-negative"):
        plot_target_distribution(pd.Series([-1.0, 2.0]), ax)


def test_plot_predicted_vs_actual_uses_log_axes_and_labels() -> None:
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()

    plot_predicted_vs_actual(
        pd.Series([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 32.0]), ax
    )

    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert ax.get_xlabel() == "Actual annual energy use (million BTU)"
    assert ax.get_ylabel() == "Predicted annual energy use (million BTU)"
    legend_labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "Perfect prediction" in legend_labels
