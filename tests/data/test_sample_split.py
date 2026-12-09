"""Tests for deterministic train/test sample assignment."""

import pandas as pd
import pytest

from recs_energy.data import create_sample_split


def make_data(
    rows_per_stratum: int = 101, second_stratum_size: int | None = None
) -> pd.DataFrame:
    """Build rows with two strata and unique IDs."""
    if second_stratum_size is None:
        second_stratum_size = rows_per_stratum
    return pd.DataFrame(
        {
            "DOEID": range(100001, 100001 + rows_per_stratum + second_stratum_size),
            "target_imputed": [False] * rows_per_stratum + [True] * second_stratum_size,
        }
    )


def test_create_sample_split_is_repeatable() -> None:
    data = make_data()

    first = create_sample_split(data)
    second = create_sample_split(data)

    pd.testing.assert_frame_equal(first, second)


def test_create_sample_split_assignment_is_independent_of_row_order() -> None:
    data = make_data()
    original = create_sample_split(data).set_index("DOEID")["sample"].sort_index()
    shuffled = create_sample_split(data.sample(frac=1, random_state=17))
    shuffled_assignments = shuffled.set_index("DOEID")["sample"].sort_index()

    pd.testing.assert_series_equal(original, shuffled_assignments)


@pytest.mark.parametrize(
    ("test_fraction", "expected_test_count"),
    [(0.1, 11), (0.25, 26), (0.4, 41)],
)
def test_create_sample_split_uses_floor_train_count_per_stratum(
    test_fraction: float, expected_test_count: int
) -> None:
    result = create_sample_split(make_data(), test_fraction=test_fraction)

    counts = result.groupby("target_imputed")["sample"].value_counts()
    assert counts.loc[False, "test"] == expected_test_count
    assert counts.loc[True, "test"] == expected_test_count
    assert counts.loc[False, "train"] == 101 - expected_test_count
    assert counts.loc[True, "train"] == 101 - expected_test_count


def test_create_sample_split_assigns_every_row() -> None:
    data = make_data()

    result = create_sample_split(data)

    assert len(result) == len(data)
    assert result["sample"].notna().all()
    assert set(result["sample"]) == {"train", "test"}


def test_create_sample_split_rejects_zero_fraction() -> None:
    with pytest.raises(ValueError, match="test_fraction"):
        create_sample_split(make_data(), test_fraction=0)


def test_create_sample_split_rejects_duplicate_ids() -> None:
    data = pd.DataFrame(
        {
            "DOEID": [100001, 100001, 100003, 100004],
            "target_imputed": [False, False, True, True],
        }
    )

    with pytest.raises(ValueError, match="unique"):
        create_sample_split(data)


def test_create_sample_split_rounds_each_unequal_stratum_separately() -> None:
    result = create_sample_split(make_data(101, 40))

    counts = result.groupby("target_imputed")["sample"].value_counts()
    assert counts.loc[False, "train"] == 75
    assert counts.loc[False, "test"] == 26
    assert counts.loc[True, "train"] == 30
    assert counts.loc[True, "test"] == 10
