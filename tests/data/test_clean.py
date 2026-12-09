"""Tests for RECS row-wise cleaning helpers."""

import pandas as pd
import pytest

from recs_energy.data import (
    heating_payer,
    heating_payer_imputed,
    target_imputed,
)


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
        ({"FUELHEAT": 1, "NGPAY": 2}, ("ZFUELHEAT", "ZNGPAY"), "ZELPAY"),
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
        ({"FUELHEAT": 3, "FOPAY": None}, ("ZFUELHEAT", "ZFOPAY"), "ZELPAY"),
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


@pytest.mark.parametrize(
    ("fuel_code", "payment_column", "payer_code", "expected"),
    [
        (5, "ELPAY", 1, "household"),
        (1, "NGPAY", 2, "included in rent or condo fee"),
        (2, "LPGPAY", 3, "partly included in rent or condo fee"),
        (3, "FOPAY", 1, "household"),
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
