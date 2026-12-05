import gzip
import hashlib
import json
import random

import httpx
import numpy as np
import pytest
from sqlalchemy import create_engine, text

from jerisk.api.schemas import parse_entry
from jerisk.data.schema import DataValidationError
from simulator import generator, run


@pytest.mark.parametrize("seed", [42, -1])
def test_generate_preserves_rng_state_even_on_invalid_seed(seed):
    before = random.getstate()
    numpy_before = np.random.get_state()
    if seed == -1:
        with pytest.raises(ValueError, match="Seed"):
            generator.generate(seed=seed)
    else:
        generator.generate(seed=seed)
    assert random.getstate() == before
    np.testing.assert_equal(np.random.get_state(), numpy_before)


def test_valid_gzip_with_wrong_notebook_fails_checksum(tmp_path):
    path = tmp_path / "notebook.gz"
    path.write_bytes(gzip.compress(b'{"cells": []}'))
    with pytest.raises(ValueError, match="notebook.gz: checksum mismatch"):
        generator.load_batch(notebook=path)


def test_reproducible_shift_and_api_contract():
    batch = generator.load_batch()
    regenerated = generator.generate()
    assert regenerated.to_csv(index=False).encode() == generator.BATCH.read_bytes()
    baseline = generator.generate(price_factor=1.03)

    def debit(df):
        return df.loc[df.cd_flag.eq("D"), "amount"].median()

    assert debit(regenerated) > 2 * debit(baseline)
    assert regenerated.posting_id.nunique() == 320
    assert set(regenerated.posting_id).isdisjoint(baseline.posting_id)
    for _, entry in batch.groupby("posting_id"):
        parse_entry(json.dumps(run.score_payload(entry)).encode())


@pytest.mark.parametrize("asset", ["batch", "notebook"])
@pytest.mark.parametrize("missing", [True, False])
def test_artifact_errors_before_replay(tmp_path, asset, missing):
    path = tmp_path / asset
    if not missing:
        path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="cannot read|checksum mismatch"):
        generator.load_batch(**{asset: path})


@pytest.mark.parametrize("invalid", ["empty", "amount", "id"])
def test_verified_bytes_still_require_valid_ledger(tmp_path, invalid, monkeypatch):
    batch = generator.load_batch()
    if invalid == "empty":
        batch = batch.iloc[:0]
    elif invalid == "amount":
        batch.loc[0, "amount"] = -2
    else:
        batch.loc[:, "posting_id"] = "inj-1"
    path = tmp_path / "batch.csv"
    batch.to_csv(path, index=False)
    monkeypatch.setattr(generator, "BATCH_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError) as error:
        generator.load_batch(batch=path)
    if invalid == "id":
        assert "namespace" in str(error.value)
    else:
        assert isinstance(error.value, DataValidationError)
        assert error.value.code == {"empty": "extract_empty", "amount": "amount_invalid"}[invalid]


@pytest.mark.parametrize("source,drift", [("typo", "on"), ("generator", "off")])
def test_invalid_configuration_before_io(monkeypatch, source, drift):
    monkeypatch.setenv("DRIFT_SOURCE", source)
    monkeypatch.setenv("DRIFT", drift)
    with pytest.raises(ValueError, match="DRIFT_SOURCE") as startup:
        run.main()
    with pytest.raises(ValueError) as direct:
        run.replay(None, "http://api", 1, drift, source=source)
    assert str(direct.value) == str(startup.value)


def test_generated_replay_resumes_and_writes_delayed_outcomes(monkeypatch):
    batch = generator.load_batch().sort_values("posting_date", kind="stable")
    ids = list(batch.posting_id.unique()[:4])
    monkeypatch.setattr(generator, "load_batch", lambda: batch[batch.posting_id.isin(ids)])
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE ground_truth(posting_id TEXT PRIMARY KEY, label, marking, is_injected, sent_at, released_at)"
            )
        )
    monkeypatch.setattr(run, "create_engine", lambda url: engine)
    monkeypatch.setattr(engine, "dispose", lambda: None)
    monkeypatch.setenv("JERISK_DATABASE_URL", "sqlite://")
    monkeypatch.setenv("DRIFT_SOURCE", "generator")
    monkeypatch.setenv("DRIFT", "on")
    monkeypatch.setattr(run, "wait_for_api", lambda url: None)
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    sent = []
    interrupt = True

    def score(client, payload):
        nonlocal interrupt
        if len(sent) == 2 and interrupt:
            interrupt = False
            raise TimeoutError("interrupted")
        sent.append(payload["posting_id"])
        return httpx.Response(
            200, json=payload, request=httpx.Request("POST", "http://api/score")
        ), run.datetime.now(run.UTC)

    monkeypatch.setattr(run, "_send_score", score)
    with pytest.raises(TimeoutError, match="interrupted"):
        run.main()
    run.main()
    assert sent == ids
    with engine.connect() as conn:
        assert conn.execute(
            text(
                "SELECT posting_id, label, marking, is_injected, unixepoch(released_at)-unixepoch(sent_at) FROM ground_truth ORDER BY rowid"
            )
        ).all() == [(posting_id, 0, 0, 0, 180) for posting_id in ids]
