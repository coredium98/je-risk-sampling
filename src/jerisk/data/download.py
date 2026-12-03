"""Download, checksum-verify and load the DIB General Ledger dataset.

Source: Zenodo record 22014653 (DOI 10.5281/zenodo.22014653), CC-BY 4.0.
"""

import hashlib
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

DIB_URL = "https://zenodo.org/records/22014653/files/journal_entries_4203.csv?download=1"
DIB_FILENAME = "journal_entries_4203.csv"
DIB_SHA256 = "ec7a9424645ec2446387aa994486844dfb13b11762a5a8c488964b5850ae0da3"

DOWNLOAD_TIMEOUT_S = 30  # per socket operation
DOWNLOAD_DEADLINE_S = 300  # whole download attempt

_CHUNK = 1 << 20
_DATE_COLUMNS = ["document_date", "posting_date", "entered_date"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` within ``DOWNLOAD_DEADLINE_S``.

    ``read1`` returns after at most one socket receive, so each blocking call is bounded by
    ``DOWNLOAD_TIMEOUT_S``; the deadline is checked after every call, EOF included. The
    worst-case overrun is therefore one socket timeout, never an unbounded stall.
    """
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_S
    with (
        urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response,
        open(dest, "wb") as out,
    ):
        while True:
            chunk = response.read1(_CHUNK)
            if time.monotonic() > deadline:
                raise TimeoutError(f"download exceeded deadline of {DOWNLOAD_DEADLINE_S}s")
            if not chunk:
                return
            out.write(chunk)


def fetch_dib(cache_dir: Path) -> Path:
    """Return the local path of the DIB CSV, downloading it once.

    A cached file is reused only if its SHA-256 matches ``DIB_SHA256``. A fresh download is
    written to a temporary file, verified, then atomically renamed into place.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / DIB_FILENAME
    if target.exists() and _sha256(target) == DIB_SHA256:
        return target

    fd, tmp_name = tempfile.mkstemp(dir=cache_dir, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        _download(DIB_URL, tmp)
        actual = _sha256(tmp)
        if actual != DIB_SHA256:
            raise ValueError(f"checksum mismatch: expected {DIB_SHA256}, got {actual}")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def load_ledger(path: Path) -> pd.DataFrame:
    """Load the ledger CSV with parsed dates and a string ``posting_id``."""
    return pd.read_csv(
        path,
        sep=";",
        dtype={"posting_id": "string"},
        parse_dates=_DATE_COLUMNS,
    )
