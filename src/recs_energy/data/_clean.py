"""Row-wise cleaning helpers and RECS variable groups."""

import numbers

import pandas as pd

RAW_CORE_VARIABLES = (
    "HDD65",
    "CDD65",
    "REGIONC",
    "TYPEHUQ",
    "YEARMADERANGE",
    "TOTSQFT_EN",
    "TYPEGLASS",
    "ADQINSUL",
    "NHSLDMEM",
    "MONEYPY",
    "ATHOME",
    "FUELHEAT",
    "USEWOOD",
    "EQUIPM",
    "TEMPHOME",
    "AIRCOND",
    "TEMPHOMEAC",
    "FUELH2O",
    "SOLAR",
)
DERIVED_CORE_VARIABLES = ("heating_payer",)
CORE_VARIABLES = RAW_CORE_VARIABLES + DERIVED_CORE_VARIABLES
SCREENING_CANDIDATES = (
    "NUMFRIG",
    "NUMFREEZ",
    "TVCOLOR",
    "SWIMPOOL",
    "WHEATSIZ",
    "HHAGE",
    "EMPLOYHH",
    "EDUCATION",
)
RAW_VARIABLES = RAW_CORE_VARIABLES + SCREENING_CANDIDATES

TARGET_IMPUTATION_COLUMNS = ("ZELAMOUNT", "ZNGAMOUNT", "ZLPAMOUNT", "ZFOAMOUNT")
HEATING_FUEL_PAYMENT_COLUMNS = {
    5: "ELPAY",
    1: "NGPAY",
    2: "LPGPAY",
    3: "FOPAY",
}
DERIVED_INPUT_VARIABLES = (
    *TARGET_IMPUTATION_COLUMNS,
    "FUELHEAT",
    *HEATING_FUEL_PAYMENT_COLUMNS.values(),
    "TYPEHUQ",
    "KOWNRENT",
)
PAYER_LABELS = {
    1: "household",
    2: "included in rent or condo fee",
    3: "partly included in rent or condo fee",
}
SPECIAL_HEATING_FUEL_LABELS = {
    7: "wood",
    99: "other fuel",
    -2: "no heating",
}
APARTMENT_HOUSING_CODES = frozenset({4, 5})
RENT_CODE = 2
INCLUDED_IN_RENT_LABEL = PAYER_LABELS[2]


def _integer_code(value: object) -> int | None:
    """Convert a numeric survey code to an integer, or return ``None``."""
    if not isinstance(value, numbers.Real):
        return None

    numeric_value = float(value)
    if not numeric_value.is_integer():
        return None
    return int(numeric_value)


def target_imputed(row: pd.Series) -> bool:
    """Identify rows with an imputed annual energy amount.

    Parameters
    ----------
    row : pandas.Series
        RECS row containing the four energy-amount imputation indicators.

    Returns
    -------
    bool
        ``True`` if any energy-amount imputation indicator is 1.
    """
    return any(_integer_code(row[column]) == 1 for column in TARGET_IMPUTATION_COLUMNS)


def heating_payer(row: pd.Series) -> str:
    """Classify who pays for the household's main heating fuel.

    A gas non-use contradiction is inferred as included in rent only for
    households renting an apartment. Other payer contradictions remain unknown.

    Parameters
    ----------
    row : pandas.Series
        RECS row containing the main heating fuel, matching payer field, housing
        type, and tenure.

    Returns
    -------
    str
        Payer category, a distinct label for wood, other fuel, or no heating,
        or ``"unknown"`` when the response cannot be classified.
    """
    fuel_code = _integer_code(row["FUELHEAT"])
    if fuel_code is None:
        return "unknown"

    special_fuel_label = SPECIAL_HEATING_FUEL_LABELS.get(fuel_code)
    if special_fuel_label is not None:
        return special_fuel_label

    payment_column = HEATING_FUEL_PAYMENT_COLUMNS.get(fuel_code)
    if payment_column is None:
        return "unknown"

    payer_code = _integer_code(row[payment_column])
    if payer_code is None:
        return "unknown"

    if payer_code == -2:
        housing_code = _integer_code(row["TYPEHUQ"])
        tenure_code = _integer_code(row["KOWNRENT"])
        if (
            fuel_code == 1
            and housing_code in APARTMENT_HOUSING_CODES
            and tenure_code == RENT_CODE
        ):
            return INCLUDED_IN_RENT_LABEL
        return "unknown"

    return PAYER_LABELS.get(payer_code, "unknown")
