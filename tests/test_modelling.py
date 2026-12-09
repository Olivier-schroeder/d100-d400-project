"""Tests for model pipelines."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from recs_energy.modelling import build_glm_pipeline, build_lgbm_pipeline


@pytest.mark.parametrize(
    "build_pipeline",
    [build_glm_pipeline, build_lgbm_pipeline],
)
def test_model_pipelines_predict_finite_positive_values(
    build_pipeline: Callable[[], Pipeline],
    toy_feature_frame: pd.DataFrame,
) -> None:
    target = pd.Series(
        np.linspace(10.0, 200.0, len(toy_feature_frame)),
        index=toy_feature_frame.index,
        name="TOTALBTU_MMBTU",
    )
    pipeline = build_pipeline()

    pipeline.fit(toy_feature_frame, target)
    predictions = pipeline.predict(toy_feature_frame)

    assert predictions.shape == (len(toy_feature_frame),)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()
