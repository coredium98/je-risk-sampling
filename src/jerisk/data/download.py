"""Download, checksum-verify and load the DIB General Ledger dataset.

Source: Zenodo record 22014653 (DOI 10.5281/zenodo.22014653), CC-BY 4.0.
"""

import hashlib
import multiprocessing
import os
import pickle
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

DIB_URL = "https://zenodo.org/records/22014653/files/journal_entries_4203.csv?download=1"
DIB_FILENAME = "journal_entries_4203.csv"
DIB_SHA256 = "ec7a9424645ec2446387aa994486844dfb13b11762a5a8c488964b5850ae0da3"

DOWNLOAD_TIMEOUT_S = 30  # per socket operation
DOWNLOAD_DEADLINE_S = 300  # whole download attempt, enforced by killing the child process

_CHUNK = 1 << 20
_DATE_COLUMNS = ["document_date", "posting_date", "entered_date"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest``; each socket operation times out after ``DOWNLOAD_TIMEOUT_S``."""
    with (
        urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response,
        open(dest, "wb") as out,
    ):
        while chunk := response.read(_CHUNK):
            out.write(chunk)


class DownloadHTTPError(OSError):
    """An HTTP error status from the download server, as the parent process receives it.

    ``urllib.error.HTTPError`` cannot cross the process boundary (unpickling it calls its
    constructor without arguments), so the child sends this instead, with the status kept.
    """

    def __init__(self, status: int, url: str):
        super().__init__(f"HTTP {status} from {url}")
        self.status = status
        self.url = url

    def __reduce__(self):
        return (type(self), (self.status, self.url))


def _child(conn, url: str, dest: Path) -> None:
    """Child-process entry: report network and file errors to the parent with their type.

    Any other exception crashes the child; the parent then raises from its exit code.
    """
    try:
        _download(url, dest)
    except urllib.error.HTTPError as exc:
        exc.close()  # it holds the response; only its status is sent
        conn.send(DownloadHTTPError(exc.code, url))
        return
    except (OSError, ValueError) as exc:  # URLError, TimeoutError are OSError
        try:
            conn.send(exc)
        except (pickle.PicklingError, TypeError, AttributeError):  # e.g. HTTPError holds a socket
            conn.send(RuntimeError(repr(exc)))
        return
    conn.send(None)


def _download_bounded(url: str, dest: Path, deadline_s: float | None = None) -> None:
    """Run ``_download`` in a child process and kill it at the deadline.

    A hard wall-clock bound: connecting, reading headers and reading the body all count,
    whatever the server does (socket timeouts alone bound each operation, not their sum).
    The child's exception, if any, is re-raised here with its original type.
    """
    deadline_s = DOWNLOAD_DEADLINE_S if deadline_s is None else deadline_s
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(sender, url, dest), daemon=True)
    proc.start()
    sender.close()
    proc.join(deadline_s)
    if proc.is_alive():
        proc.kill()
        proc.join()
        raise TimeoutError(f"download exceeded deadline of {deadline_s}s")
    error = receiver.recv() if receiver.poll() else None
    if error is None and proc.exitcode != 0:
        error = RuntimeError(f"download process exited with code {proc.exitcode}")
    if error is not None:
        raise error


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
        _download_bounded(DIB_URL, tmp)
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
