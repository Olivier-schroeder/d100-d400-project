"""Tests for model evaluation metrics."""

import pytest

from recs_energy.evaluation import evaluate_predictions, gini


def test_perfect_predictions_have_zero_error_and_deviance() -> None:
    actual = [10.0, 20.0, 30.0]
    metrics = evaluate_predictions(actual, actual)

    for metric in ("bias", "mae", "rmse", "deviance"):
        assert metrics[metric] == pytest.approx(0.0, abs=1e-12)


def test_overprediction_metrics_and_ranking() -> None:
    actual = [10, 20, 30]
    predicted = [11, 22, 33]
    metrics = evaluate_predictions(actual, predicted)

    assert metrics["bias"] == pytest.approx(2.0)
    assert metrics["mae"] == pytest.approx(2.0)
    # errors 1, 2, 3 -> sqrt((1 + 4 + 9) / 3)
    assert metrics["rmse"] == pytest.approx((14 / 3) ** 0.5)
    assert metrics["gini"] == pytest.approx(gini(actual, actual))
