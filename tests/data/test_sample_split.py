"""Tests for deterministic train/test sample assignment."""

import pandas as pd
import pytest

from recs_energy.data import _sample_split, train_test_split


def make_data(rows_per_stratum: int = 101) -> pd.DataFrame:
    """Build rows with two strata and unique IDs."""
    return pd.DataFrame(
        {
            "DOEID": range(100001, 100001 + rows_per_stratum * 2),
            "target_imputed": [False] * rows_per_stratum + [True] * rows_per_stratum,
        }
    )


def test_train_test_split_is_repeatable() -> None:
    data = make_data()

    first = train_test_split(data)
    second = train_test_split(data)

    pd.testing.assert_frame_equal(first, second)


def test_train_test_split_assignment_is_independent_of_row_order() -> None:
    data = make_data()
    original = train_test_split(data).set_index("DOEID")["sample"].sort_index()
    shuffled = train_test_split(data.sample(frac=1, random_state=17))
    shuffled_assignments = shuffled.set_index("DOEID")["sample"].sort_index()

    pd.testing.assert_series_equal(original, shuffled_assignments)


def test_train_test_split_breaks_hash_ties_by_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SameDigest:
        def hexdigest(self) -> str:
            return "same"

    monkeypatch.setattr(
        _sample_split.hashlib,
        "md5",
        lambda *args, **kwargs: SameDigest(),
    )
    data = make_data(rows_per_stratum=4)

    original = train_test_split(data).set_index("DOEID")["sample"].sort_index()
    shuffled = (
        train_test_split(data.iloc[::-1]).set_index("DOEID")["sample"].sort_index()
    )

    pd.testing.assert_series_equal(original, shuffled)
    assert original.loc[100004] == "test"
    assert original.loc[100008] == "test"


@pytest.mark.parametrize(
    ("test_fraction", "expected_test_count"),
    [(0.1, 11), (0.25, 26), (0.4, 41)],
)
def test_train_test_split_uses_floor_train_count_per_stratum(
    test_fraction: float, expected_test_count: int
) -> None:
    result = train_test_split(make_data(), test_fraction=test_fraction)

    counts = result.groupby("target_imputed")["sample"].value_counts()
    assert counts.loc[False, "test"] == expected_test_count
    assert counts.loc[True, "test"] == expected_test_count
    assert counts.loc[False, "train"] == 101 - expected_test_count
    assert counts.loc[True, "train"] == 101 - expected_test_count


def test_train_test_split_assigns_every_row() -> None:
    data = make_data()

    result = train_test_split(data)

    assert len(result) == len(data)
    assert result["sample"].notna().all()
    assert set(result["sample"]) == {"train", "test"}


def test_train_test_split_does_not_modify_input() -> None:
    data = make_data()
    original = data.copy(deep=True)

    train_test_split(data)

    pd.testing.assert_frame_equal(data, original)


@pytest.mark.parametrize(
    "test_fraction",
    [0, 1, -0.1, 1.1, float("nan"), float("inf")],
)
def test_train_test_split_rejects_invalid_fraction(test_fraction: float) -> None:
    with pytest.raises(ValueError, match="test_fraction"):
        train_test_split(make_data(), test_fraction=test_fraction)


@pytest.mark.parametrize(
    ("missing_column", "expected_message"),
    [
        ("DOEID", "Missing ID column"),
        ("target_imputed", "Missing strata column"),
    ],
)
def test_train_test_split_rejects_missing_columns(
    missing_column: str, expected_message: str
) -> None:
    data = make_data().drop(columns=missing_column)

    with pytest.raises(ValueError, match=expected_message):
        train_test_split(data)


def test_train_test_split_rejects_duplicate_ids() -> None:
    data = pd.DataFrame(
        {
            "DOEID": [100001, 100001, 100003, 100004],
            "target_imputed": [False, False, True, True],
        }
    )

    with pytest.raises(ValueError, match="unique"):
        train_test_split(data)
