"""Shared test fixtures."""

from collections.abc import Callable
from pathlib import Path

import pytest

from recs_energy.data import _load_data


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
