"""Tests for RECS row-wise cleaning helpers."""

import pandas as pd
import pytest

from recs_energy.data._clean import heating_payer, target_imputed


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
        (5, "ELPAY", 2, "included in rent or condo fee"),
        (5, "ELPAY", 3, "shared"),
        (1, "NGPAY", 1, "household"),
        (1, "NGPAY", 2, "included in rent or condo fee"),
        (1, "NGPAY", 3, "shared"),
        (2, "LPGPAY", 1, "household"),
        (2, "LPGPAY", 2, "included in rent or condo fee"),
        (2, "LPGPAY", 3, "shared"),
        (3, "FOPAY", 1, "household"),
        (3, "FOPAY", 2, "included in rent or condo fee"),
        (3, "FOPAY", 3, "shared"),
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
        (99, "FOPAY", 1),
        (7, "FOPAY", 1),
        (-2, "FOPAY", 1),
        (None, "FOPAY", 1),
        (3, "FOPAY", 99),
        (1, "NGPAY", -2),
        (3, "FOPAY", None),
    ],
)
def test_heating_payer_returns_unknown_for_unusable_codes(
    fuel_code: int | None, payment_column: str, payer_code: int | None
) -> None:
    row = pd.Series({"FUELHEAT": fuel_code, payment_column: payer_code})

    assert heating_payer(row) == "unknown"
