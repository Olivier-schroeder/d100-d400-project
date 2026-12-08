"""Tests for RECS row-wise cleaning helpers."""

import pandas as pd
import pytest

from recs_energy.data import (
    DERIVED_INPUT_VARIABLES,
    heating_payer,
    heating_payer_imputed,
    target_imputed,
)
from recs_energy.data._clean import _integer_code


def test_derived_input_variables_include_heating_payer_requirements() -> None:
    assert {
        "FUELHEAT",
        "ELPAY",
        "NGPAY",
        "LPGPAY",
        "FOPAY",
        "TYPEHUQ",
        "KOWNRENT",
        "ZFUELHEAT",
        "ZELPAY",
        "ZNGPAY",
        "ZLPGPAY",
        "ZFOPAY",
        "ZTYPEHUQ",
        "ZKOWNRENT",
    }.issubset(DERIVED_INPUT_VARIABLES)


def _heating_payer_imputation_row(inputs: dict[str, object]) -> pd.Series:
    flags = (
        "ZFUELHEAT",
        "ZELPAY",
        "ZNGPAY",
        "ZLPGPAY",
        "ZFOPAY",
        "ZTYPEHUQ",
        "ZKOWNRENT",
    )
    row: dict[str, object] = dict.fromkeys(flags, 0)
    row.update(inputs)
    return pd.Series(row)


@pytest.mark.parametrize(
    ("inputs", "relevant_flags", "unused_flag"),
    [
        ({"FUELHEAT": None}, ("ZFUELHEAT",), "ZELPAY"),
        ({"FUELHEAT": 7}, ("ZFUELHEAT",), "ZELPAY"),
        ({"FUELHEAT": 98}, ("ZFUELHEAT",), "ZELPAY"),
        ({"FUELHEAT": 5, "ELPAY": 1}, ("ZFUELHEAT", "ZELPAY"), "ZNGPAY"),
        ({"FUELHEAT": 1, "NGPAY": 2}, ("ZFUELHEAT", "ZNGPAY"), "ZELPAY"),
        ({"FUELHEAT": 2, "LPGPAY": 3}, ("ZFUELHEAT", "ZLPGPAY"), "ZELPAY"),
        ({"FUELHEAT": 3, "FOPAY": 99}, ("ZFUELHEAT", "ZFOPAY"), "ZELPAY"),
        ({"FUELHEAT": 3, "FOPAY": None}, ("ZFUELHEAT", "ZFOPAY"), "ZELPAY"),
        (
            {"FUELHEAT": 1, "NGPAY": -2, "TYPEHUQ": 4, "KOWNRENT": 2},
            ("ZFUELHEAT", "ZNGPAY", "ZTYPEHUQ", "ZKOWNRENT"),
            "ZELPAY",
        ),
        (
            {"FUELHEAT": 1, "NGPAY": -2, "TYPEHUQ": 2, "KOWNRENT": 1},
            ("ZFUELHEAT", "ZNGPAY"),
            "ZTYPEHUQ",
        ),
        (
            {"FUELHEAT": 2, "LPGPAY": -2, "TYPEHUQ": 4, "KOWNRENT": 2},
            ("ZFUELHEAT", "ZLPGPAY"),
            "ZTYPEHUQ",
        ),
    ],
)
def test_heating_payer_imputed_uses_only_branch_relevant_flags(
    inputs: dict[str, object],
    relevant_flags: tuple[str, ...],
    unused_flag: str,
) -> None:
    row = _heating_payer_imputation_row(inputs)

    assert not heating_payer_imputed(row)
    for flag in relevant_flags:
        row[flag] = 1
        assert heating_payer_imputed(row)
        row[flag] = 0

    row[unused_flag] = 1
    assert not heating_payer_imputed(row)


@pytest.mark.parametrize(
    ("inputs", "missing_flag"),
    [
        ({"FUELHEAT": None}, "ZFUELHEAT"),
        ({"FUELHEAT": 5, "ELPAY": 1}, "ZELPAY"),
        (
            {"FUELHEAT": 1, "NGPAY": -2, "TYPEHUQ": 4, "KOWNRENT": 2},
            "ZTYPEHUQ",
        ),
        (
            {"FUELHEAT": 1, "NGPAY": -2, "TYPEHUQ": 4, "KOWNRENT": 2},
            "ZKOWNRENT",
        ),
    ],
)
def test_heating_payer_imputed_requires_relevant_flag_columns(
    inputs: dict[str, object], missing_flag: str
) -> None:
    row = _heating_payer_imputation_row(inputs).drop(missing_flag)

    with pytest.raises(KeyError, match=missing_flag):
        heating_payer_imputed(row)


@pytest.mark.parametrize(
    "imputation_column",
    ("ZELAMOUNT", "ZNGAMOUNT", "ZLPAMOUNT", "ZFOAMOUNT"),
)
def test_target_imputed_is_true_when_any_amount_was_imputed(
    imputation_column: str,
) -> None:
    row = pd.Series(
        {
            "ZELAMOUNT": 0,
            "ZNGAMOUNT": 0,
            "ZLPAMOUNT": 0,
            "ZFOAMOUNT": 0,
        }
    )
    row[imputation_column] = 1

    assert target_imputed(row)


@pytest.mark.parametrize(
    "values",
    [
        {"ZELAMOUNT": 0, "ZNGAMOUNT": 0, "ZLPAMOUNT": 0, "ZFOAMOUNT": 0},
        {"ZELAMOUNT": -2, "ZNGAMOUNT": None, "ZLPAMOUNT": 0, "ZFOAMOUNT": 0},
    ],
)
def test_target_imputed_is_false_without_a_one_code(
    values: dict[str, int | None],
) -> None:
    assert not target_imputed(pd.Series(values))


@pytest.mark.parametrize(("value", "expected"), [(5.0, 5), (float("nan"), None)])
def test_integer_code_handles_float_and_nan(value: float, expected: int | None) -> None:
    assert _integer_code(value) == expected


@pytest.mark.parametrize(
    ("fuel_code", "payment_column", "payer_code", "expected"),
    [
        (5, "ELPAY", 1, "household"),
        (5, "ELPAY", 2, "included in rent or condo fee"),
        (5, "ELPAY", 3, "partly included in rent or condo fee"),
        (1, "NGPAY", 1, "household"),
        (1, "NGPAY", 2, "included in rent or condo fee"),
        (1, "NGPAY", 3, "partly included in rent or condo fee"),
        (2, "LPGPAY", 1, "household"),
        (2, "LPGPAY", 2, "included in rent or condo fee"),
        (2, "LPGPAY", 3, "partly included in rent or condo fee"),
        (3, "FOPAY", 1, "household"),
        (3, "FOPAY", 2, "included in rent or condo fee"),
        (3, "FOPAY", 3, "partly included in rent or condo fee"),
    ],
)
def test_heating_payer_uses_the_selected_fuel_payment(
    fuel_code: int, payment_column: str, payer_code: int, expected: str
) -> None:
    row = pd.Series({"FUELHEAT": fuel_code, payment_column: payer_code})

    assert heating_payer(row) == expected


@pytest.mark.parametrize(
    ("fuel_code", "payment_column", "payer_code"),
    [
        (None, "FOPAY", 1),
        (3, "FOPAY", 99),
        (1, "NGPAY", -2),
        (3, "FOPAY", None),
    ],
)
def test_heating_payer_returns_unknown_for_unusable_codes(
    fuel_code: int | None, payment_column: str, payer_code: int | None
) -> None:
    row = pd.Series(
        {
            "FUELHEAT": fuel_code,
            payment_column: payer_code,
            "TYPEHUQ": 2,
            "KOWNRENT": 1,
        }
    )

    assert heating_payer(row) == "unknown"


@pytest.mark.parametrize(
    ("fuel_code", "expected"),
    [(-2, "no heating"), (7, "wood"), (99, "other fuel")],
)
def test_heating_payer_keeps_special_fuel_levels(fuel_code: int, expected: str) -> None:
    assert heating_payer(pd.Series({"FUELHEAT": fuel_code})) == expected


@pytest.mark.parametrize("housing_code", [4, 5])
def test_gas_nonuse_for_renting_apartment_is_inferred_included(
    housing_code: int,
) -> None:
    row = pd.Series(
        {
            "FUELHEAT": 1,
            "NGPAY": -2,
            "TYPEHUQ": housing_code,
            "KOWNRENT": 2,
        }
    )

    assert heating_payer(row) == "included in rent or condo fee"


@pytest.mark.parametrize(
    ("fuel_code", "payment_column", "housing_code", "tenure_code"),
    [
        (1, "NGPAY", 2, 2),
        (1, "NGPAY", 4, 1),
        (2, "LPGPAY", 4, 2),
    ],
)
def test_other_nonuse_contradictions_remain_unknown(
    fuel_code: int, payment_column: str, housing_code: int, tenure_code: int
) -> None:
    row = pd.Series(
        {
            "FUELHEAT": fuel_code,
            payment_column: -2,
            "TYPEHUQ": housing_code,
            "KOWNRENT": tenure_code,
        }
    )

    assert heating_payer(row) == "unknown"


@pytest.mark.parametrize("missing_column", ["TYPEHUQ", "KOWNRENT"])
def test_gas_nonuse_inference_requires_housing_and_tenure(
    missing_column: str,
) -> None:
    row = pd.Series(
        {
            "FUELHEAT": 1,
            "NGPAY": -2,
            "TYPEHUQ": 4,
            "KOWNRENT": 2,
        }
    ).drop(missing_column)

    with pytest.raises(KeyError, match=missing_column):
        heating_payer(row)
