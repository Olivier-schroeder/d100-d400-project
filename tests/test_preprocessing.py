"""Tests for feature-screening constants."""

import pandas as pd
import pytest
from scipy.stats.contingency import association as contingency_association

from recs_energy.data import CORE_VARIABLES, SCREENING_CANDIDATES
from recs_energy.preprocessing import (
    ASSOCIATION_THRESHOLD,
    IMPUTATION_FLAG_COLUMNS,
    IMPUTED_SHARE_THRESHOLD,
    MISSING_SHARE_THRESHOLD,
    MISSING_VALUES,
    NOMINAL_TYPES,
    NUMERIC_TYPES,
    TOP_VALUE_SHARE_THRESHOLD,
    VARIABLE_TYPES,
    build_decision_table,
    eta,
    find_redundant_pairs,
    pair_association,
    screen_features,
    summarize_variables,
)


def test_variable_types_cover_core_and_candidate_variables() -> None:
    expected_variables = set(CORE_VARIABLES) | set(SCREENING_CANDIDATES)

    assert set(VARIABLE_TYPES) == expected_variables
    assert set(IMPUTATION_FLAG_COLUMNS) == expected_variables
    assert set(VARIABLE_TYPES.values()) <= {
        "continuous",
        "ordinal",
        "nominal",
        "binary",
    }


def test_binary_variables_are_treated_as_nominal() -> None:
    assert NOMINAL_TYPES == {"nominal", "binary"}
    assert NUMERIC_TYPES == {"continuous", "ordinal"}


def test_variables_without_imputation_flags_are_explicit() -> None:
    assert {
        variable for variable, flag in IMPUTATION_FLAG_COLUMNS.items() if flag is None
    } == {"HDD65", "CDD65", "REGIONC", "USEWOOD", "SOLAR"}
    assert IMPUTATION_FLAG_COLUMNS["SQFTRANGE"] == "ZSQFTRANGE"
    assert IMPUTATION_FLAG_COLUMNS["heating_payer"] == "heating_payer_imputed"


def test_missing_values_include_only_unknown_payer_label() -> None:
    assert MISSING_VALUES == {"heating_payer": frozenset({"unknown"})}


def test_feature_screening_thresholds() -> None:
    assert IMPUTED_SHARE_THRESHOLD == 0.25
    assert MISSING_SHARE_THRESHOLD == 0.10
    assert TOP_VALUE_SHARE_THRESHOLD == 0.98
    assert ASSOCIATION_THRESHOLD == 0.7


def test_eta_is_one_when_values_are_constant_within_each_group() -> None:
    categories = pd.Series(["a", "a", "b", "b"])
    values = pd.Series([1.0, 1.0, 3.0, 3.0])

    assert eta(categories, values) == 1.0


def test_eta_is_zero_when_group_means_are_equal() -> None:
    categories = pd.Series(["a", "a", "b", "b"])
    values = pd.Series([1.0, 3.0, 2.0, 2.0])

    assert eta(categories, values) == 0.0


def test_eta_matches_absolute_point_biserial_correlation_for_two_groups() -> None:
    categories = pd.Series([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    values = pd.Series([1.0, 2.0, 4.0, 8.0, 10.0, 12.0])

    assert eta(categories, values) == pytest.approx(abs(categories.corr(values)))


def test_eta_returns_zero_for_constant_numeric_values() -> None:
    categories = pd.Series(["a", "a", "b"])
    values = pd.Series([5.0, 5.0, 5.0])

    assert eta(categories, values) == 0.0


@pytest.mark.parametrize(
    ("left_name", "right_name", "values"),
    [
        ("HDD65", "CDD65", [1, 2, 3, 4]),
        ("REGIONC", "FUELHEAT", ["a", "b", "a", "b"]),
        ("REGIONC", "HDD65", [0, 0, 1, 1]),
    ],
)
def test_pair_association_of_identical_columns_is_one(
    left_name: str, right_name: str, values: list[object]
) -> None:
    data = pd.DataFrame({left_name: values, right_name: values})

    assert pair_association(data, left_name, right_name) == 1.0


def test_pair_association_of_constant_columns_is_zero() -> None:
    data = pd.DataFrame({"HDD65": [1, 1, 1], "CDD65": [1, 1, 1]})

    assert pair_association(data, "HDD65", "CDD65") == 0.0


@pytest.mark.parametrize(
    ("left_name", "right_name", "left", "right"),
    [
        ("HDD65", "CDD65", [1, 1, 2, 2], [1, 2, 1, 2]),
        ("REGIONC", "FUELHEAT", ["a", "a", "b", "b"], ["x", "y", "x", "y"]),
        ("REGIONC", "HDD65", ["a", "a", "b", "b"], [1, 3, 2, 2]),
    ],
)
def test_pair_association_of_independent_columns_is_zero(
    left_name: str,
    right_name: str,
    left: list[object],
    right: list[object],
) -> None:
    data = pd.DataFrame({left_name: left, right_name: right})

    assert pair_association(data, left_name, right_name) == pytest.approx(0.0)


def test_pair_association_measures_agree_for_binary_variables() -> None:
    left = pd.Series([0, 0, 1, 1])
    right = pd.Series([0, 0, 1, 1])
    data = pd.DataFrame({"AIRCOND": left, "SWIMPOOL": right})

    cramer = pair_association(data, "AIRCOND", "SWIMPOOL")
    spearman = abs(left.corr(right, method="spearman"))
    correlation_ratio = eta(left, right)

    assert cramer == pytest.approx(1.0)
    assert cramer == pytest.approx(spearman)
    assert cramer == pytest.approx(correlation_ratio)


def test_pair_association_excludes_minus_two_on_numeric_sides() -> None:
    numeric_pair = pd.DataFrame({"HDD65": [1, 2, 3, -2], "CDD65": [2, 4, 6, 0]})
    nominal_numeric_pair = pd.DataFrame(
        {
            "REGIONC": ["a", "a", "b", "b"],
            "HHAGE": [1, 2, 3, -2],
        }
    )

    assert pair_association(numeric_pair, "HDD65", "CDD65") == 1.0
    assert pair_association(nominal_numeric_pair, "REGIONC", "HHAGE") == eta(
        nominal_numeric_pair["REGIONC"][:3], nominal_numeric_pair["HHAGE"][:3]
    )


def test_pair_association_excludes_minus_two_on_nominal_sides() -> None:
    data = pd.DataFrame(
        {
            "REGIONC": ["a", "a", "b", "b", "-2", "-2"],
            "FUELHEAT": ["x", "y", "x", "y", "x", "x"],
        }
    )
    expected = contingency_association(
        pd.crosstab(data["REGIONC"][:4], data["FUELHEAT"][:4]), method="cramer"
    )

    assert pair_association(data, "REGIONC", "FUELHEAT") == pytest.approx(expected)


def test_pair_association_numeric_left_nominal_right_uses_eta() -> None:
    data = pd.DataFrame(
        {
            "HDD65": [1.0, 2.0, 3.0, 7.0],
            "REGIONC": ["a", "a", "b", "b"],
        }
    )

    assert pair_association(data, "HDD65", "REGIONC") == pytest.approx(
        eta(data["REGIONC"], data["HDD65"])
    )


def test_pair_association_excludes_unknown_heating_payer() -> None:
    data = pd.DataFrame(
        {
            "heating_payer": ["household", "unknown", "included", "household"],
            "REGIONC": ["a", "b", "b", "a"],
        }
    )
    expected = contingency_association(
        pd.crosstab(data["heating_payer"].drop(index=1), data["REGIONC"].drop(index=1)),
        method="cramer",
    )

    assert pair_association(data, "heating_payer", "REGIONC") == pytest.approx(expected)


def make_screening_data(row_count: int) -> pd.DataFrame:
    variables = [*CORE_VARIABLES, *SCREENING_CANDIDATES]
    data = pd.DataFrame({variable: [0] * row_count for variable in variables})
    data["heating_payer"] = ["household"] * row_count
    flag_columns = {
        value for value in IMPUTATION_FLAG_COLUMNS.values() if value is not None
    }
    for flag_column in flag_columns:
        if flag_column == "heating_payer_imputed":
            data[flag_column] = [False] * row_count
        else:
            data[flag_column] = [0] * row_count
    return data


def test_summarize_variables_reports_known_shares() -> None:
    data = make_screening_data(5)
    data["heating_payer"] = ["household", "unknown", "unknown", None, "partly"]
    data["heating_payer_imputed"] = [True, False, True, False, False]
    data["FUELHEAT"] = [99, -2, -2, -2, None]
    data["REGIONC"] = ["a", None, "b", "a", "b"]

    summary = summarize_variables(data).set_index("variable")

    assert summary.loc["heating_payer", "imputed_share"] == pytest.approx(0.4)
    assert summary.loc["heating_payer", "missing_share"] == pytest.approx(0.6)
    assert summary.loc["heating_payer", "top_value_share"] == pytest.approx(0.5)
    assert summary.loc["FUELHEAT", "missing_share"] == pytest.approx(0.2)
    assert summary.loc["FUELHEAT", "not_applicable_share"] == pytest.approx(0.6)
    assert summary.loc["FUELHEAT", "top_value_share"] == pytest.approx(0.75)
    assert summary.loc["REGIONC", "missing_share"] == pytest.approx(0.2)
    assert pd.isna(summary.loc["HDD65", "imputed_share"])


def test_summarize_variables_uses_direct_imputation_flag_for_size_band() -> None:
    data = make_screening_data(4)
    data["ZSQFTRANGE"] = [1, 0, 0, 0]

    summary = summarize_variables(data).set_index("variable")

    assert summary.loc["SQFTRANGE", "imputed_share"] == pytest.approx(0.25)


def test_find_redundant_pairs_flags_associations_at_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def association_score(
        data: pd.DataFrame, left_variable: str, right_variable: str
    ) -> float:
        del data
        if {left_variable, right_variable} == {"HDD65", "CDD65"}:
            return ASSOCIATION_THRESHOLD
        return 0.0

    monkeypatch.setattr("recs_energy.preprocessing.pair_association", association_score)

    result = find_redundant_pairs(make_screening_data(1))

    assert len(result) == 1
    assert result.iloc[0]["association"] == ASSOCIATION_THRESHOLD
    assert result.columns.tolist() == [
        "left_variable",
        "right_variable",
        "association",
    ]


def _variable_summary(
    overrides: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    overrides = overrides or {}
    return pd.DataFrame(
        [
            {
                "variable": variable,
                "imputed_share": overrides.get(variable, {}).get("imputed_share", 0.0),
                "missing_share": overrides.get(variable, {}).get("missing_share", 0.0),
                "top_value_share": overrides.get(variable, {}).get(
                    "top_value_share", 0.0
                ),
            }
            for variable in (*CORE_VARIABLES, *SCREENING_CANDIDATES)
        ]
    )


def _empty_redundant_pairs() -> pd.DataFrame:
    return pd.DataFrame(columns=["left_variable", "right_variable", "association"])


@pytest.mark.parametrize(
    ("metric", "threshold"),
    [
        ("imputed_share", IMPUTED_SHARE_THRESHOLD),
        ("missing_share", MISSING_SHARE_THRESHOLD),
        ("top_value_share", TOP_VALUE_SHARE_THRESHOLD),
    ],
)
@pytest.mark.parametrize("offset", [-0.001, 0.0])
def test_quality_threshold_below_or_at_boundary_keeps_core_variable(
    metric: str, threshold: float, offset: float
) -> None:
    summary = _variable_summary({"HDD65": {metric: threshold + offset}})

    decision = build_decision_table(summary, _empty_redundant_pairs()).set_index(
        "variable"
    )

    assert decision.loc["HDD65", "decision"] == "keep"


@pytest.mark.parametrize(
    ("metric", "threshold", "reason_phrase"),
    [
        ("imputed_share", IMPUTED_SHARE_THRESHOLD, "imputed share"),
        ("missing_share", MISSING_SHARE_THRESHOLD, "missing share"),
        ("top_value_share", TOP_VALUE_SHARE_THRESHOLD, "top-value share"),
    ],
)
def test_quality_threshold_just_above_drops_core_variable(
    metric: str, threshold: float, reason_phrase: str
) -> None:
    summary = _variable_summary({"HDD65": {metric: threshold + 0.001}})

    decision = build_decision_table(summary, _empty_redundant_pairs()).set_index(
        "variable"
    )

    assert decision.loc["HDD65", "decision"] == "drop"
    assert reason_phrase in str(decision.loc["HDD65", "reason"])


def test_core_variable_drops_redundant_candidate() -> None:
    summary = _variable_summary()
    redundant = pd.DataFrame(
        [
            {
                "left_variable": "HDD65",
                "right_variable": "NUMFRIG",
                "association": 0.9,
            }
        ]
    )

    decision = build_decision_table(summary, redundant).set_index("variable")

    assert decision.loc["HDD65", "decision"] == "keep"
    assert decision.loc["NUMFRIG", "decision"] == "drop"
    assert "HDD65" in str(decision.loc["NUMFRIG", "reason"])


@pytest.mark.parametrize(
    ("left_variable", "right_variable"),
    [("HDD65", "CDD65"), ("NUMFRIG", "NUMFREEZ")],
)
def test_redundant_variables_of_same_kind_require_review(
    left_variable: str, right_variable: str
) -> None:
    summary = _variable_summary()
    redundant = pd.DataFrame(
        [
            {
                "left_variable": left_variable,
                "right_variable": right_variable,
                "association": 0.9,
            }
        ]
    )

    decision = build_decision_table(summary, redundant).set_index("variable")

    assert decision.loc[left_variable, "decision"] == "review"
    assert decision.loc[right_variable, "decision"] == "review"


def test_screen_features_rejects_test_rows() -> None:
    data = make_screening_data(2)
    data["sample"] = ["train", "test"]

    with pytest.raises(ValueError, match="test"):
        screen_features(data)


def test_screen_features_requires_sample_column() -> None:
    with pytest.raises(ValueError, match="sample"):
        screen_features(make_screening_data(2))


def test_screen_features_returns_all_tables_for_training_rows() -> None:
    data = make_screening_data(3)
    data["sample"] = ["train"] * 3

    summary, redundant_pairs, decision_table = screen_features(data)

    assert len(summary) == len(CORE_VARIABLES) + len(SCREENING_CANDIDATES)
    assert redundant_pairs.columns.tolist() == [
        "left_variable",
        "right_variable",
        "association",
    ]
    assert decision_table["decision"].isin(["keep", "drop", "review"]).all()


def test_quality_failed_variable_does_not_affect_redundancy_decision() -> None:
    summary = _variable_summary({"HDD65": {"imputed_share": 0.3}})
    redundant = pd.DataFrame(
        [
            {
                "left_variable": "HDD65",
                "right_variable": "NUMFRIG",
                "association": 0.9,
            }
        ]
    )

    decision = build_decision_table(summary, redundant).set_index("variable")

    assert decision.loc["HDD65", "decision"] == "drop"
    assert decision.loc["NUMFRIG", "decision"] == "keep"


def test_candidate_dropped_by_core_does_not_trigger_another_review() -> None:
    summary = _variable_summary()
    redundant = pd.DataFrame(
        [
            {
                "left_variable": "HDD65",
                "right_variable": "NUMFRIG",
                "association": 0.9,
            },
            {
                "left_variable": "NUMFRIG",
                "right_variable": "NUMFREEZ",
                "association": 0.9,
            },
        ]
    )

    decision = build_decision_table(summary, redundant).set_index("variable")

    assert decision.loc["NUMFRIG", "decision"] == "drop"
    assert decision.loc["NUMFREEZ", "decision"] == "keep"
