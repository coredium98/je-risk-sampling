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
