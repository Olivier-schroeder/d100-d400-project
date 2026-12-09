"""Tests for loading the raw RECS datasets."""

import hashlib
from pathlib import Path

import pytest

from recs_energy.data import _load_data, load_data

CSV_CONTENT = b"SERIAL,VALUE\n1,12\n2,34\n"


def test_missing_file_downloads_and_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_download
) -> None:
    monkeypatch.setattr(
        _load_data, "RECS_CSV_SHA256", hashlib.sha256(CSV_CONTENT).hexdigest()
    )
    download_calls: list[tuple[str, Path]] = []
    fake_download(CSV_CONTENT, download_calls)

    result = load_data(data_dir=tmp_path)

    assert result.shape == (2, 2)
    assert len(download_calls) == 1
    assert download_calls[0][1] == tmp_path / _load_data.RECS_CSV_FILENAME


def test_hash_mismatch_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / _load_data.RECS_CSV_FILENAME).write_bytes(CSV_CONTENT)
    monkeypatch.setattr(_load_data, "RECS_CSV_SHA256", "0" * 64)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_data(data_dir=tmp_path)
