"""Feature-screening constants and preprocessing helpers."""

import math
from collections.abc import Sequence
from itertools import combinations
from typing import Literal

import pandas as pd
from scipy.stats.contingency import association as contingency_association

from recs_energy.data import CORE_VARIABLES, SCREENING_CANDIDATES

VariableType = Literal["continuous", "ordinal", "nominal", "binary"]

VARIABLE_TYPES: dict[str, VariableType] = {
    "HDD65": "continuous",
    "CDD65": "continuous",
    "REGIONC": "nominal",
    "TYPEHUQ": "nominal",
    "YEARMADERANGE": "ordinal",
    "SQFTRANGE": "ordinal",
    "TYPEGLASS": "ordinal",
    "ADQINSUL": "ordinal",
    "NHSLDMEM": "ordinal",
    "MONEYPY": "ordinal",
    "ATHOME": "ordinal",
    "FUELHEAT": "nominal",
    "USEWOOD": "binary",
    "EQUIPM": "nominal",
    "TEMPHOME": "continuous",
    "AIRCOND": "binary",
    "TEMPHOMEAC": "continuous",
    "FUELH2O": "nominal",
    "SOLAR": "binary",
    "heating_payer": "nominal",
    "NUMFRIG": "ordinal",
    "NUMFREEZ": "ordinal",
    "TVCOLOR": "ordinal",
    "SWIMPOOL": "binary",
    "WHEATSIZ": "nominal",
    "HHAGE": "continuous",
    "EMPLOYHH": "nominal",
    "EDUCATION": "ordinal",
}
NUMERIC_TYPES = frozenset({"continuous", "ordinal"})
NOMINAL_TYPES = frozenset({"nominal", "binary"})

# ``None`` means no flag exists, so the imputed share is reported as NaN.
# TOTSQFT_EN was replaced because its main input SQFTEST exceeds the imputation
# threshold; SQFTRANGE uses its direct respondent-reported imputation flag.
IMPUTATION_FLAG_COLUMNS: dict[str, str | None] = {
    "HDD65": None,
    "CDD65": None,
    "REGIONC": None,
    "TYPEHUQ": "ZTYPEHUQ",
    "YEARMADERANGE": "ZYEARMADERANGE",
    "SQFTRANGE": "ZSQFTRANGE",
    "TYPEGLASS": "ZTYPEGLASS",
    "ADQINSUL": "ZADQINSUL",
    "NHSLDMEM": "ZNHSLDMEM",
    "MONEYPY": "ZMONEYPY",
    "ATHOME": "ZATHOME",
    "FUELHEAT": "ZFUELHEAT",
    "USEWOOD": None,
    "EQUIPM": "ZEQUIPM",
    "TEMPHOME": "ZTEMPHOME",
    "AIRCOND": "ZAIRCOND",
    "TEMPHOMEAC": "ZTEMPHOMEAC",
    "FUELH2O": "ZFUELH2O",
    "SOLAR": None,
    "heating_payer": "heating_payer_imputed",
    "NUMFRIG": "ZNUMFRIG",
    "NUMFREEZ": "ZNUMFREEZ",
    "TVCOLOR": "ZTVCOLOR",
    "SWIMPOOL": "ZSWIMPOOL",
    "WHEATSIZ": "ZWHEATSIZ",
    "HHAGE": "ZHHAGE",
    "EMPLOYHH": "ZEMPLOYHH",
    "EDUCATION": "ZEDUCATION",
}

MISSING_VALUES: dict[str, frozenset[str]] = {
    "heating_payer": frozenset({"unknown"}),
}

IMPUTED_SHARE_THRESHOLD = 0.25
MISSING_SHARE_THRESHOLD = 0.10
TOP_VALUE_SHARE_THRESHOLD = 0.98
ASSOCIATION_THRESHOLD = 0.7

# Units
THOUSAND_BTU_PER_MILLION_BTU = 1_000.0


def to_million_btu(thousand_btu: pd.Series) -> pd.Series:
    """Convert energy values from thousand Btu to million Btu.

    Parameters
    ----------
    thousand_btu : pandas.Series
        Energy consumption measured in thousand Btu.

    Returns
    -------
    pandas.Series
        Energy consumption measured in million Btu.
    """
    return thousand_btu / THOUSAND_BTU_PER_MILLION_BTU


def mean_variance_table(
    data: pd.DataFrame,
    target: str,
    group_columns: Sequence[str],
    min_count: int = 30,
) -> pd.DataFrame:
    """Summarize target means and sample variances for sufficiently large groups.

    Parameters
    ----------
    data : pandas.DataFrame
        Data containing the target and grouping columns.
    target : str
        Name of the numeric target column.
    group_columns : sequence of str
        Target-free columns defining the groups.
    min_count : int, default=30
        Minimum number of non-missing target values required to keep a group.

    Returns
    -------
    pandas.DataFrame
        One row per retained group with its count, mean, and sample variance.

    Raises
    ------
    KeyError
        If the target or any grouping column is missing.
    TypeError
        If the target column is not numeric.
    ValueError
        If no grouping columns are provided, the target is also a grouping
        column, or ``min_count`` is less than two.
    """
    if not group_columns or isinstance(group_columns, str):
        raise ValueError("group_columns must be a non-empty sequence of columns")
    if target in group_columns:
        raise ValueError("target cannot also be a grouping column")
    if min_count < 2:
        raise ValueError("min_count must be at least 2")

    required_columns = [*group_columns, target]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise KeyError(f"Missing columns: {', '.join(missing_columns)}")
    if not pd.api.types.is_numeric_dtype(data[target]):
        raise TypeError(f"Target column {target!r} must be numeric")

    group_statistics = (
        data.groupby(list(group_columns), observed=True, dropna=True)[target]
        .agg(count="count", mean="mean", variance="var")
        .reset_index()
    )
    return group_statistics.loc[group_statistics["count"] >= min_count].reset_index(
        drop=True
    )


def eta(categories: pd.Series, values: pd.Series) -> float:
    """Calculate eta, the correlation ratio of numeric values to categories.

    Rows with a missing category or value are excluded. If the remaining
    numeric values have zero total variance, the result is zero.

    Parameters
    ----------
    categories : pandas.Series
        Categorical group labels.
    values : pandas.Series
        Numeric observations aligned with ``categories``.

    Returns
    -------
    float
        The square root of between-group sum of squares divided by total sum
        of squares.
    """
    pairs = pd.DataFrame({"category": categories, "value": values}).dropna()
    numeric_values = pd.to_numeric(pairs["value"])
    grand_mean = numeric_values.mean()
    total_variance = ((numeric_values - grand_mean) ** 2).sum()
    if total_variance == 0:
        return 0.0

    group_statistics = numeric_values.groupby(pairs["category"], observed=True).agg(
        ["count", "mean"]
    )
    between_group_variance = (
        (group_statistics["mean"] - grand_mean) ** 2 * group_statistics["count"]
    ).sum()
    ratio = between_group_variance / total_variance
    return math.sqrt(min(1.0, max(0.0, ratio)))


def _missing_value_mask(variable: str, values: pd.Series) -> pd.Series:
    missing = values.isna()
    for missing_value in MISSING_VALUES.get(variable, frozenset()):
        missing |= values.eq(missing_value).fillna(False)
    return missing


def pair_association(
    data: pd.DataFrame, left_variable: str, right_variable: str
) -> float:
    """Calculate the configured association measure for a variable pair.

    Numeric and ordinal pairs use absolute Spearman correlation; two nominal
    variables use Cramér's V; mixed nominal/numeric pairs use eta. Missing
    values and ``-2`` not-applicable rows are excluded on both sides.

    Parameters
    ----------
    data : pandas.DataFrame
        Data containing the variables to compare.
    left_variable : str
        Name of the first variable.
    right_variable : str
        Name of the second variable.

    Returns
    -------
    float
        Association strength between zero and one.
    """
    left_type = VARIABLE_TYPES[left_variable]
    right_type = VARIABLE_TYPES[right_variable]
    left_values = data[left_variable]
    right_values = data[right_variable]
    valid = ~_missing_value_mask(left_variable, left_values)
    valid &= ~_missing_value_mask(right_variable, right_values)

    left_is_numeric = left_type in NUMERIC_TYPES
    right_is_numeric = right_type in NUMERIC_TYPES
    valid &= ~_not_applicable_mask(left_values)
    valid &= ~_not_applicable_mask(right_values)

    left_values = left_values[valid]
    right_values = right_values[valid]
    if left_values.empty:
        return 0.0
    if left_values.nunique(dropna=True) < 2 or right_values.nunique(dropna=True) < 2:
        return 0.0
    if left_values.reset_index(drop=True).equals(right_values.reset_index(drop=True)):
        return 1.0

    if left_is_numeric and right_is_numeric:
        correlation = left_values.corr(right_values, method="spearman")
        return float(abs(correlation)) if pd.notna(correlation) else 0.0

    if not left_is_numeric and not right_is_numeric:
        contingency_table = pd.crosstab(left_values, right_values)
        if min(contingency_table.shape) < 2:
            return 0.0
        result = contingency_association(contingency_table, method="cramer")
        return float(result) if math.isfinite(result) else 0.0

    if left_is_numeric:
        return eta(right_values, left_values)
    return eta(left_values, right_values)


def _not_applicable_mask(values: pd.Series) -> pd.Series:
    return values.eq(-2).fillna(False) | values.eq("-2").fillna(False)


def summarize_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize imputation, missing, not-applicable, and top-value shares.

    Imputed share is NaN when no imputation flag exists. Derived variables can
    map to multiple input flags; any flagged input marks the output as imputed.
    Missing share excludes ``-2``; top-value share uses non-missing values and
    includes ``-2``.

    Parameters
    ----------
    data : pandas.DataFrame
        Data containing all screened variables and available imputation flags.

    Returns
    -------
    pandas.DataFrame
        One row per core or candidate variable with the requested shares.
    """
    row_count = len(data)
    rows: list[dict[str, str | float]] = []

    for variable in (*CORE_VARIABLES, *SCREENING_CANDIDATES):
        values = data[variable]
        missing_mask = _missing_value_mask(variable, values)
        flag_column = IMPUTATION_FLAG_COLUMNS[variable]

        if row_count == 0:
            imputed_share = math.nan if flag_column is None else 0.0
            missing_share = 0.0
            not_applicable_share = 0.0
        else:
            if flag_column is None:
                imputed_share = math.nan
            else:
                imputed_share = float(
                    data[flag_column].eq(1).fillna(False).sum() / row_count
                )
            missing_share = float(missing_mask.sum() / row_count)
            not_applicable_share = float(_not_applicable_mask(values).sum() / row_count)

        observed_values = values[~missing_mask]
        top_value_counts = observed_values.value_counts(normalize=True, dropna=True)
        top_value_share = (
            float(top_value_counts.max()) if not top_value_counts.empty else 0.0
        )
        rows.append(
            {
                "variable": variable,
                "imputed_share": imputed_share,
                "missing_share": missing_share,
                "not_applicable_share": not_applicable_share,
                "top_value_share": top_value_share,
            }
        )

    return pd.DataFrame(rows)


def find_redundant_pairs(data: pd.DataFrame) -> pd.DataFrame:
    """Find variable pairs whose association reaches the screening threshold.

    Parameters
    ----------
    data : pandas.DataFrame
        Data containing all core and candidate variables.

    Returns
    -------
    pandas.DataFrame
        High-association pairs and their association score.
    """
    variables = (*CORE_VARIABLES, *SCREENING_CANDIDATES)
    rows: list[dict[str, str | float]] = []

    for left_variable, right_variable in combinations(variables, 2):
        strength = pair_association(data, left_variable, right_variable)
        if strength < ASSOCIATION_THRESHOLD:
            continue

        rows.append(
            {
                "left_variable": left_variable,
                "right_variable": right_variable,
                "association": strength,
            }
        )

    return pd.DataFrame(
        rows,
        columns=["left_variable", "right_variable", "association"],
    )


def build_decision_table(
    variable_summary: pd.DataFrame, redundant_pairs: pd.DataFrame
) -> pd.DataFrame:
    """Assign keep, drop, or review decisions to screened variables.

    Quality failures drop a variable, including core variables. For redundant
    pairs, a core variable takes precedence over a candidate; pairs within the
    same core/candidate group require manual review.

    Parameters
    ----------
    variable_summary : pandas.DataFrame
        Output from :func:`summarize_variables`.
    redundant_pairs : pandas.DataFrame
        Output from :func:`find_redundant_pairs`.

    Returns
    -------
    pandas.DataFrame
        One row per screened variable with its decision and explanation.
    """
    variables = (*CORE_VARIABLES, *SCREENING_CANDIDATES)
    quality_reasons: dict[str, list[str]] = {variable: [] for variable in variables}
    quality_rules = (
        ("imputed_share", IMPUTED_SHARE_THRESHOLD, "imputed share exceeds 25%"),
        ("missing_share", MISSING_SHARE_THRESHOLD, "missing share exceeds 10%"),
        ("top_value_share", TOP_VALUE_SHARE_THRESHOLD, "top-value share exceeds 98%"),
    )
    for metric, threshold, reason in quality_rules:
        above_threshold = (
            pd.to_numeric(variable_summary[metric], errors="coerce")
            .gt(threshold)
            .fillna(False)
        )
        failed_variables = variable_summary.loc[above_threshold, "variable"].astype(str)
        for variable in failed_variables:
            quality_reasons[variable].append(reason)

    core_redundancies: dict[str, set[str]] = {}
    manual_reviews: dict[str, set[str]] = {}

    # Apply core-over-candidate precedence before assigning any manual reviews.
    for left_value, right_value in redundant_pairs[
        ["left_variable", "right_variable"]
    ].itertuples(index=False, name=None):
        left_variable = str(left_value)
        right_variable = str(right_value)
        if quality_reasons[left_variable] or quality_reasons[right_variable]:
            continue

        left_is_core = left_variable in CORE_VARIABLES
        right_is_core = right_variable in CORE_VARIABLES
        if left_is_core != right_is_core:
            candidate = right_variable if left_is_core else left_variable
            core = left_variable if left_is_core else right_variable
            core_redundancies.setdefault(candidate, set()).add(core)

    for left_value, right_value in redundant_pairs[
        ["left_variable", "right_variable"]
    ].itertuples(index=False, name=None):
        left_variable = str(left_value)
        right_variable = str(right_value)
        if (
            quality_reasons[left_variable]
            or quality_reasons[right_variable]
            or left_variable in core_redundancies
            or right_variable in core_redundancies
        ):
            continue
        left_is_core = left_variable in CORE_VARIABLES
        right_is_core = right_variable in CORE_VARIABLES
        if left_is_core == right_is_core:
            manual_reviews.setdefault(left_variable, set()).add(right_variable)
            manual_reviews.setdefault(right_variable, set()).add(left_variable)

    rows: list[dict[str, str]] = []
    for variable in variables:
        if quality_reasons[variable]:
            decision = "drop"
            reason = "; ".join(quality_reasons[variable])
        elif variable in core_redundancies:
            decision = "drop"
            cores = ", ".join(sorted(core_redundancies[variable]))
            reason = f"redundant with core variable(s): {cores}"
        elif variable in manual_reviews:
            decision = "review"
            partners = ", ".join(sorted(manual_reviews[variable]))
            reason = f"manual review with: {partners}"
        else:
            decision = "keep"
            reason = "no quality or redundancy rule was triggered"

        rows.append(
            {
                "variable": variable,
                "decision": decision,
                "reason": reason,
            }
        )

    return pd.DataFrame(rows, columns=["variable", "decision", "reason"])


def screen_features(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run quality, redundancy, and decision-table feature screening.

    Parameters
    ----------
    data : pandas.DataFrame
        Training data containing all core and candidate variables.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        Variable summary, redundant-pair table, and decision table.

    Raises
    ------
    ValueError
        If ``data`` has no ``sample`` column or contains any row labeled
        ``"test"`` in that column.
    """
    if "sample" not in data.columns:
        raise ValueError("Feature screening requires a 'sample' column")
    if data["sample"].eq("test").fillna(False).any():
        raise ValueError("Feature screening cannot include rows labeled 'test'")

    variable_summary = summarize_variables(data)
    redundant_pairs = find_redundant_pairs(data)
    decision_table = build_decision_table(variable_summary, redundant_pairs)
    return variable_summary, redundant_pairs, decision_table
