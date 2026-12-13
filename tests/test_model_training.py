"""Tests for model-training data loading."""

from pathlib import Path

import pytest

from recs_energy import model_training
from recs_energy.data import _prepared_data


def test_load_training_data_reports_missing_prepared_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(_prepared_data, "PROCESSED_DATA_DIR", tmp_path)

    with pytest.raises(
        FileNotFoundError,
        match="run notebooks/eda_cleaning.ipynb first",
    ):
        model_training.load_training_data()
