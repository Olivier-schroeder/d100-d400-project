"""Shared test fixtures."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from recs_energy.data import _load_data


@pytest.fixture
def toy_feature_frame() -> pd.DataFrame:
    """Return twelve toy rows containing all retained feature columns."""
    return pd.DataFrame(
        {
            "HDD65": list(range(500, 6001, 500)),
            "CDD65": list(range(100, 1201, 100)),
            "REGIONC": ["NORTHEAST", "SOUTH", "MIDWEST", "WEST"] * 3,
            "TYPEHUQ": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2],
            "YEARMADERANGE": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "SQFTRANGE": [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
            "TYPEGLASS": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2],
            "ADQINSUL": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2],
            "NHSLDMEM": [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
            "MONEYPY": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
            "ATHOME": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
            "FUELHEAT": [-2, 1, 2, 3, 4, 5, -2, 1, 2, 3, 4, 5],
            "USEWOOD": [0, 1] * 6,
            "EQUIPM": [-2, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, -2],
            "TEMPHOME": [68, -2, 72, 70, 69, 71, -2, 73, 68, 70, 72, 69],
            "AIRCOND": [0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            "TEMPHOMEAC": [-2, 70, 72, -2, 68, 71, 73, -2, 70, 72, 69, 68],
            "FUELH2O": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
            "SOLAR": [-2, 0, 1, -2, 0, 1, -2, 0, 1, -2, 0, 1],
            "heating_payer": [
                "unknown",
                "household",
                "included in rent or condo fee",
                "partly included in rent or condo fee",
            ]
            * 3,
            "NUMFRIG": [1, 1, 2, 2, 3, 1, 2, 3, 1, 2, 3, 4],
            "NUMFREEZ": [0, 0, 1, 1, 2, 0, 1, 2, 0, 1, 2, 3],
            "TVCOLOR": [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            "SWIMPOOL": [0, 1, -2, 0, 1, -2, 0, 1, -2, 0, 1, -2],
            "WHEATSIZ": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6],
            "HHAGE": [25, 35, 45, 55, 65, 30, 40, 50, 60, 70, 35, 45],
            "EMPLOYHH": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
            "EDUCATION": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2],
        }
    )


@pytest.fixture
def fake_download(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[bytes, list[tuple[str, Path]]], None]:
    """Install a downloader that writes supplied content to its destination."""

    def install_fake_download(
        content: bytes, download_calls: list[tuple[str, Path]]
    ) -> None:
        def download(
            url: str, destination: Path, expected_sha256: str | None = None
        ) -> None:
            download_calls.append((url, destination))
            destination.write_bytes(content)

        monkeypatch.setattr(_load_data, "_download_file", download)

    return install_fake_download
