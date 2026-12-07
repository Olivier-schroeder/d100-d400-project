"""Download and load raw RECS 2020 datasets."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

from recs_energy.paths import RAW_DATA_DIR

RECS_CSV_URL = (
    "https://www.eia.gov/consumption/residential/data/2020/csv/recs2020_public_v7.csv"
)
RECS_CSV_FILENAME = "recs2020_public_v7.csv"
RECS_CSV_SHA256 = "8d5f6d3120d2cbc2535151c7d455e7a536ca9768f773e15edd45932ec38b3592"
RECS_CODEBOOK_URL = (
    "https://www.eia.gov/consumption/residential/data/2020/xls/RECS%202020%20Codebook%20for%20"
    "Public%20File%20-%20v7.xlsx"
)
RECS_CODEBOOK_FILENAME = "RECS 2020 Codebook for Public File - v7.xlsx"
RECS_CODEBOOK_SHA256 = (
    "747f5a3d39a1f3b34c4f5041a388c556664497bb4c74c5cac71a97f157f0ad07"
)


def _download_file(url: str, destination: Path) -> None:
    """Download a file atomically to the destination.

    Parameters
    ----------
    url : str
        URL of the file to download.
    destination : pathlib.Path
        Local path where the downloaded file will be stored.

    Raises
    ------
    urllib.error.URLError
        If the download fails. The error includes manual-download guidance.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urlopen(url) as response:
                shutil.copyfileobj(response, temporary_file)
        os.replace(temporary_path, destination)
    except URLError as error:
        raise URLError(
            f"Could not download {url}. Manually download the file and save it "
            f"to {destination}."
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _verify_sha256(path: Path, expected_hash: str) -> None:
    """Raise an error if a file does not match its expected SHA-256 hash.

    Parameters
    ----------
    path : pathlib.Path
        Path to the file to verify.
    expected_hash : str
        Expected SHA-256 digest in hexadecimal form.

    Raises
    ------
    ValueError
        If the file's digest does not match the expected digest.
    """
    with path.open("rb") as file:
        actual_hash = hashlib.file_digest(file, "sha256").hexdigest()

    if actual_hash != expected_hash:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_hash}, got {actual_hash}."
        )


def load_data(
    *, data_dir: Path = RAW_DATA_DIR, force_download: bool = False
) -> pd.DataFrame:
    """Load the raw RECS 2020 public-use microdata.

    Parameters
    ----------
    data_dir : pathlib.Path, default=RAW_DATA_DIR
        Directory where the raw CSV is stored.
    force_download : bool, default=False
        Download the CSV again even if it is already present.

    Returns
    -------
    pandas.DataFrame
        Unmodified rows and columns from the RECS 2020 CSV.
    """
    csv_path = data_dir / RECS_CSV_FILENAME
    if force_download or not csv_path.exists():
        _download_file(RECS_CSV_URL, csv_path)

    _verify_sha256(csv_path, RECS_CSV_SHA256)
    return pd.read_csv(csv_path, low_memory=False)


def load_codebook(
    *, data_dir: Path = RAW_DATA_DIR, force_download: bool = False
) -> pd.DataFrame:
    """Load the RECS 2020 public-file codebook.

    Parameters
    ----------
    data_dir : pathlib.Path, default=RAW_DATA_DIR
        Directory where the codebook workbook is stored.
    force_download : bool, default=False
        Download the codebook again even if it is already present.

    Returns
    -------
    pandas.DataFrame
        Codebook worksheet with its first title row skipped.
    """
    codebook_path = data_dir / RECS_CODEBOOK_FILENAME
    if force_download or not codebook_path.exists():
        _download_file(RECS_CODEBOOK_URL, codebook_path)

    _verify_sha256(codebook_path, RECS_CODEBOOK_SHA256)
    return pd.read_excel(codebook_path, header=1)
