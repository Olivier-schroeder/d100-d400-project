"""Row-wise cleaning helpers for RECS data."""

import pandas as pd

TARGET_IMPUTATION_COLUMNS = ("ZELAMOUNT", "ZNGAMOUNT", "ZLPAMOUNT", "ZFOAMOUNT")
HEATING_FUEL_PAYMENT_COLUMNS = {
    5: "ELPAY",
    1: "NGPAY",
    2: "LPGPAY",
    3: "FOPAY",
}
PAYER_LABELS = {
    1: "household",
    2: "included in rent or condo fee",
    3: "shared",
}


def _integer_code(value: object) -> int | None:
    """Convert a numeric survey code to an integer, or return ``None``."""
    if pd.isna(value):
        return None

    try:
        numeric_value = float(str(value))
    except (OverflowError, TypeError, ValueError):
        return None

    if not numeric_value.is_integer():
        return None
    return int(numeric_value)


def target_imputed(row: pd.Series) -> bool:
    """Return whether any annual energy amount was imputed for a row."""
    return any(_integer_code(row[column]) == 1 for column in TARGET_IMPUTATION_COLUMNS)


def heating_payer(row: pd.Series) -> str:
    """Return who pays for the main heating fuel, or ``"unknown"``.

    Code 99, unsupported fuels, missing values, and a not-applicable payer code
    for the selected heating fuel are treated as unknown.
    """
    fuel_code = _integer_code(row["FUELHEAT"])
    if fuel_code is None:
        return "unknown"

    payment_column = HEATING_FUEL_PAYMENT_COLUMNS.get(fuel_code)
    if payment_column is None:
        return "unknown"

    payer_code = _integer_code(row[payment_column])
    if payer_code is None:
        return "unknown"
    return PAYER_LABELS.get(payer_code, "unknown")
