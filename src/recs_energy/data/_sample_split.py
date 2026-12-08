"""Deterministic stratified train/test sample."""

import hashlib
import math
from fractions import Fraction

import pandas as pd

TEST_FRACTION = 0.25


def create_sample_split(
    data: pd.DataFrame,
    *,
    id_column: str = "DOEID",
    strata_column: str = "target_imputed",
    test_fraction: float = TEST_FRACTION,
) -> pd.DataFrame:
    """Create deterministic, stratified train/test sample assignments.

    Within each stratum, rows are ranked by the MD5 digest of their string ID,
    with the ID itself breaking any digest ties. The first
    ``floor(n * (1 - test_fraction))`` rows are assigned to train; remaining
    rows go to test. For example, 101 rows at the default fraction yield
    75 train rows and 26 test rows. A one-row stratum has no train rows and is
    therefore assigned entirely to test.

    Parameters
    ----------
    data : pandas.DataFrame
        Input rows to assign. The input is not modified.
    id_column : str, default="DOEID"
        Column containing unique row identifiers.
    strata_column : str, default="target_imputed"
        Column whose values define independent strata.
    test_fraction : float, default=TEST_FRACTION
        Desired test share, strictly between zero and one.

    Returns
    -------
    pandas.DataFrame
        A copy of ``data`` with a categorical ``sample`` column containing
        ``"train"`` or ``"test"``.

    Raises
    ------
    ValueError
        If ``test_fraction`` is outside ``(0, 1)``, either requested column is
        missing, IDs contain missing values, or IDs are not unique after
        conversion to strings.
    """
    if not math.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1, exclusive")
    if id_column not in data.columns:
        raise ValueError(f"Missing ID column: {id_column}")
    if strata_column not in data.columns:
        raise ValueError(f"Missing strata column: {strata_column}")

    identifiers = data[id_column]
    if identifiers.isna().any():
        raise ValueError(f"ID column {id_column} must not contain missing values")

    identifier_text = identifiers.map(str)
    if identifier_text.duplicated().any():
        raise ValueError(f"ID column {id_column} must contain unique values")

    hashes = [
        hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()
        for value in identifier_text
    ]
    train_fraction = 1 - Fraction(str(test_fraction))
    samples = [""] * len(data)
    groups = data.groupby(strata_column, sort=False, dropna=False).indices.values()

    for positions in groups:
        ranked_positions = sorted(
            positions,
            key=lambda position: (hashes[position], identifier_text.iloc[position]),
        )
        train_count = (
            len(ranked_positions)
            * train_fraction.numerator
            // train_fraction.denominator
        )
        for position in ranked_positions[:train_count]:
            samples[position] = "train"
        for position in ranked_positions[train_count:]:
            samples[position] = "test"

    result = data.copy()
    result["sample"] = pd.Categorical(samples, categories=["train", "test"])
    return result
