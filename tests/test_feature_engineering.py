"""Tests for feature-engineering transformers and preprocessors."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from recs_energy.feature_engineering import (
    NotApplicableIndicator,
    build_glm_preprocessor,
    build_lgbm_preprocessor,
)


@pytest.mark.parametrize(
    ("training_values", "new_values", "expected_values", "expected_indicators"),
    [
        ([10.0, -2.0, 30.0], [5.0, -2.0, 25.0], [5.0, 20.0, 25.0], [0, 1, 0]),
        ([2.0, 4.0, 6.0], [3.0, 5.0], [3.0, 5.0], [0, 0]),
        ([10.0, -2.0, 30.0], [-2.0, 100.0], [20.0, 100.0], [1, 0]),
    ],
)
def test_not_applicable_indicator_uses_fit_median(
    training_values: list[float],
    new_values: list[float],
    expected_values: list[float],
    expected_indicators: list[int],
) -> None:
    transformer = NotApplicableIndicator()
    transformer.fit(pd.DataFrame({"TEMPHOME": training_values}))

    transformed = transformer.transform(pd.DataFrame({"TEMPHOME": new_values}))

    np.testing.assert_array_equal(transformed["TEMPHOME"], expected_values)
    np.testing.assert_array_equal(
        transformed["TEMPHOME_not_applicable"], expected_indicators
    )
    assert transformer.get_feature_names_out().tolist() == [
        "TEMPHOME",
        "TEMPHOME_not_applicable",
    ]


def test_not_applicable_indicator_rejects_missing_columns() -> None:
    transformer = NotApplicableIndicator().fit(
        pd.DataFrame({"TEMPHOME": [10.0, -2.0, 30.0]})
    )

    with pytest.raises(ValueError, match="Missing columns: TEMPHOME"):
        transformer.transform(pd.DataFrame({"OTHER": [1.0]}))


def test_both_preprocessors_transform_toy_data_without_missing_values() -> None:
    data = pd.DataFrame(
        {
            "HDD65": [500, 1500, 2500, 3500],
            "CDD65": [100, 200, 300, 400],
            "REGIONC": ["NORTHEAST", "SOUTH", "MIDWEST", "WEST"],
            "TYPEHUQ": [1, 2, 4, 5],
            "YEARMADERANGE": [1, 2, 3, 4],
            "SQFTRANGE": [1, 2, 3, 4],
            "TYPEGLASS": [1, 1, 2, 2],
            "ADQINSUL": [1, 2, 3, 4],
            "NHSLDMEM": [1, 2, 3, 4],
            "MONEYPY": [1, 2, 3, 4],
            "ATHOME": [1, 2, 3, 4],
            "FUELHEAT": [-2, 1, 5, 3],
            "USEWOOD": [0, 1, 0, 1],
            "EQUIPM": [1, 2, -2, 3],
            "TEMPHOME": [68.0, -2.0, 72.0, 70.0],
            "AIRCOND": [0, 1, 1, 0],
            "TEMPHOMEAC": [-2.0, 70.0, 72.0, 68.0],
            "FUELH2O": [1, 2, 3, 4],
            "SOLAR": [-2, 0, 1, -2],
            "heating_payer": [
                "unknown",
                "household",
                "included in rent or condo fee",
                "partly included in rent or condo fee",
            ],
            "NUMFRIG": [1, 1, 2, 2],
            "NUMFREEZ": [0, 0, 1, 1],
            "TVCOLOR": [0, 1, 2, 3],
            "SWIMPOOL": [0, 1, -2, 1],
            "WHEATSIZ": [1, 2, 3, 4],
            "HHAGE": [35, 40, 45, 50],
            "EMPLOYHH": [1, 2, 3, 4],
            "EDUCATION": [1, 2, 3, 4],
        }
    )

    for build_preprocessor in (
        build_glm_preprocessor,
        build_lgbm_preprocessor,
    ):
        preprocessor = build_preprocessor()
        transformed = preprocessor.fit_transform(data)
        dense = transformed.toarray() if issparse(transformed) else transformed
        feature_names = preprocessor.get_feature_names_out()

        assert dense.shape[0] == len(data)
        assert dense.shape[1] == len(feature_names)
        assert np.isfinite(dense).all()
        assert any("TEMPHOME_not_applicable" in name for name in feature_names)
        assert any("TEMPHOMEAC_not_applicable" in name for name in feature_names)
        assert any("FUELHEAT_-2" in name for name in feature_names)
        assert any("heating_payer_missing" in name for name in feature_names)

        cdd_column = next(
            index
            for index, name in enumerate(feature_names)
            if name.endswith("__CDD65")
        )
        temperature_column = next(
            index
            for index, name in enumerate(feature_names)
            if name.endswith("__TEMPHOME")
        )
        if build_preprocessor is build_glm_preprocessor:
            np.testing.assert_allclose(dense[:, cdd_column].mean(), 0.0, atol=1e-12)
            np.testing.assert_allclose(dense[:, cdd_column].std(), 1.0, atol=1e-12)
            np.testing.assert_allclose(
                dense[:, temperature_column].mean(), 0.0, atol=1e-12
            )
            np.testing.assert_allclose(
                dense[:, temperature_column].std(), 1.0, atol=1e-12
            )
        else:
            np.testing.assert_array_equal(dense[:, cdd_column], data["CDD65"])
            np.testing.assert_array_equal(
                dense[:, temperature_column], [68.0, 70.0, 72.0, 70.0]
            )
