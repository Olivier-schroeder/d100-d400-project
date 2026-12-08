"""Tests for loading the raw RECS datasets."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.error import URLError

import pandas as pd
import pytest

from recs_energy.data import _load_data, load_codebook, load_data

CSV_CONTENT = b"SERIAL,VALUE\n1,12\n2,34\n"


@pytest.mark.parametrize(
    ("force_download", "should_download"),
    [(False, False), (True, True)],
)
def test_existing_file_downloads_only_when_forced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_download,
    force_download: bool,
    should_download: bool,
) -> None:
    csv_path = tmp_path / _load_data.RECS_CSV_FILENAME
    csv_path.write_bytes(CSV_CONTENT)
    monkeypatch.setattr(
        _load_data, "RECS_CSV_SHA256", hashlib.sha256(CSV_CONTENT).hexdigest()
    )
    download_calls: list[tuple[str, Path]] = []
    fake_download(CSV_CONTENT, download_calls)

    result = load_data(data_dir=tmp_path, force_download=force_download)

    assert result.shape == (2, 2)
    assert result.to_dict(orient="list") == {"SERIAL": [1, 2], "VALUE": [12, 34]}
    assert bool(download_calls) is should_download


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


def test_load_codebook_uses_second_row_as_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_download
) -> None:
    workbook = BytesIO()
    pd.DataFrame(
        [["RECS Codebook", None], ["Code", "Description"], [1, "Yes"]]
    ).to_excel(workbook, header=False, index=False)
    workbook_content = workbook.getvalue()
    monkeypatch.setattr(
        _load_data,
        "RECS_CODEBOOK_SHA256",
        hashlib.sha256(workbook_content).hexdigest(),
    )

    fake_download(workbook_content, [])

    result = load_codebook(data_dir=tmp_path)

    assert result.columns.tolist() == ["Code", "Description"]
    assert result.to_dict(orient="records") == [{"Code": 1, "Description": "Yes"}]


def test_failed_download_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "dataset.csv"
    destination.write_bytes(b"previous data")

    def fail_download(url: str, *, timeout: float) -> None:
        assert timeout == 30
        raise ConnectionResetError("connection reset")

    monkeypatch.setattr(_load_data, "urlopen", fail_download)

    with pytest.raises(URLError, match="Manually download the file"):
        _load_data._download_file("https://example.test/dataset.csv", destination)

    assert destination.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [destination]


def test_hash_mismatch_does_not_replace_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "dataset.csv"
    destination.write_bytes(b"previous data")
    monkeypatch.setattr(
        _load_data, "urlopen", lambda url, timeout: BytesIO(b"corrupted data")
    )

    with pytest.raises(ValueError, match="SHA-256 mismatch") as error:
        _load_data._download_file(
            "https://example.test/dataset.csv", destination, "0" * 64
        )

    assert str(destination) in str(error.value)
    assert destination.read_bytes() == b"previous data"
    assert list(tmp_path.iterdir()) == [destination]
