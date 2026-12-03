import hashlib
from pathlib import Path

import pandas as pd
import pytest

from jerisk.data import download
from jerisk.data.download import fetch_dib
from jerisk.data.schema import REQUIRED_COLUMNS, TRAINING_COLUMNS
from jerisk.data.split import holdout_split, split_by_year


def _entry_labels(df: pd.DataFrame) -> pd.Series:
    return df.groupby("posting_id")["label"].max()


def test_fixture_has_all_markings(sample_ledger):
    assert set(range(1, 9)) <= set(sample_ledger["marking"].unique())
    assert (_entry_labels(sample_ledger) == 1).sum() >= 60


def test_load_parses_dates(sample_ledger):
    for col in ("document_date", "posting_date", "entered_date"):
        assert pd.api.types.is_datetime64_any_dtype(sample_ledger[col]), col
    assert pd.api.types.is_string_dtype(sample_ledger["posting_id"])
    assert list(sample_ledger.columns) == list(REQUIRED_COLUMNS)


def test_training_columns_subset_of_required():
    assert set(TRAINING_COLUMNS) <= set(REQUIRED_COLUMNS)
    assert len(REQUIRED_COLUMNS) == 19


def test_split_keeps_entries_whole(sample_ledger):
    a, b = split_by_year(sample_ledger)
    assert set(a.posting_id).isdisjoint(b.posting_id)
    assert len(a) + len(b) == len(sample_ledger)
    assert len(a) > 0 and len(b) > 0


def test_holdout_is_frozen(sample_ledger):
    a, _ = split_by_year(sample_ledger)
    assert holdout_split(a)[2] == holdout_split(a)[2]
    tr, ho, _ = holdout_split(a)
    assert set(tr.posting_id).isdisjoint(ho.posting_id)
    assert len(tr) + len(ho) == len(a)


def test_holdout_stratified(sample_ledger):
    a, _ = split_by_year(sample_ledger)
    tr, ho, _ = holdout_split(a)
    assert (_entry_labels(tr) == 1).sum() > 0
    assert (_entry_labels(ho) == 1).sum() > 0


def test_fetch_uses_cache_without_download(tmp_path, monkeypatch):
    payload = b"posting_id;x\na_1;1\n"
    cached = tmp_path / download.DIB_FILENAME
    cached.write_bytes(payload)
    monkeypatch.setattr(download, "DIB_SHA256", hashlib.sha256(payload).hexdigest())

    def boom(url, dest):
        raise AssertionError("must not download when the cache is valid")

    monkeypatch.setattr(download, "_download", boom)
    assert fetch_dib(tmp_path) == cached


def test_fetch_rejects_bad_checksum(tmp_path, monkeypatch):
    def fake_download(url, dest):
        Path(dest).write_bytes(b"tampered")

    monkeypatch.setattr(download, "_download", fake_download)
    with pytest.raises(ValueError, match="checksum"):
        fetch_dib(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_fetch_downloads_and_caches(tmp_path, monkeypatch):
    payload = b"posting_id;x\na_1;1\n"
    monkeypatch.setattr(download, "DIB_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(download, "_download", lambda url, dest: Path(dest).write_bytes(payload))
    path = fetch_dib(tmp_path)
    assert path.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir()] == [download.DIB_FILENAME]


class _FakeResponse:
    def __init__(self, chunks):
        self._chunks = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        return next(self._chunks, b"")

    read1 = read


def test_download_passes_finite_timeout(tmp_path, monkeypatch):
    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["timeout"] = timeout
        return _FakeResponse([b"abc"])

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    download._download("http://example.invalid/x", tmp_path / "x")
    assert seen["timeout"] == download.DOWNLOAD_TIMEOUT_S


def test_fetch_timeout_propagates_and_removes_part(tmp_path, monkeypatch):
    def fake_urlopen(url, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(TimeoutError):
        fetch_dib(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_fetch_enforces_total_deadline(tmp_path, monkeypatch):
    ticks = iter(range(1000))
    monkeypatch.setattr(download.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(download, "DOWNLOAD_DEADLINE_S", 5)
    endless = _FakeResponse(iter(lambda: b"x", None))
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda url, timeout=None: endless)
    with pytest.raises(TimeoutError, match="deadline"):
        fetch_dib(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_fetch_deadline_checked_at_late_eof(tmp_path, monkeypatch):
    # Codex re-review: the last read returns EOF after the deadline has passed.
    payload = b"abc"
    monkeypatch.setattr(download, "DIB_SHA256", hashlib.sha256(payload).hexdigest())
    clock = iter([0, 0] + [301] * 100)  # deadline set, chunk check in time, then late EOF
    monkeypatch.setattr(download.time, "monotonic", lambda: next(clock))
    response = _FakeResponse(iter([payload]))
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda url, timeout=None: response)
    with pytest.raises(TimeoutError, match="deadline"):
        fetch_dib(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_reads_with_read1(tmp_path, monkeypatch):
    # read1 returns after at most one socket receive, so one blocking call is bounded by
    # DOWNLOAD_TIMEOUT_S; read(n) can loop over many receives.
    calls = []

    class Spy(_FakeResponse):
        def read(self, size=-1):
            raise AssertionError("read() must not be used")

        def read1(self, size=-1):
            calls.append(size)
            return next(self._chunks, b"")

    monkeypatch.setattr(download.urllib.request, "urlopen", lambda url, timeout=None: Spy([b"a"]))
    download._download("http://example.invalid/x", tmp_path / "x")
    assert calls


def _ledger(rows):
    return pd.DataFrame(
        {
            "posting_id": [r[0] for r in rows],
            "posting_date": pd.to_datetime([r[1] for r in rows]),
            "label": 0,
        }
    )


def test_split_rejects_out_of_range_year():
    df = _ledger([("ok_1", "2023-05-01"), ("bad_9", "2022-12-31"), ("ok_2", "2024-01-02")])
    with pytest.raises(ValueError, match="bad_9"):
        split_by_year(df)


def test_split_error_lists_at_most_five_ids():
    df = _ledger([(f"bad_{i}", "2025-01-01") for i in range(8)])
    with pytest.raises(ValueError) as exc:
        split_by_year(df)
    assert "bad_4" in str(exc.value) and "bad_5" not in str(exc.value)


def test_split_mixed_year_entry_stays_whole_on_first_line_year():
    df = _ledger([("m_1", "2023-12-31"), ("m_1", "2024-01-01"), ("n_1", "2024-03-01")])
    a, b = split_by_year(df)
    assert list(a.posting_id) == ["m_1", "m_1"]
    assert list(b.posting_id) == ["n_1"]
