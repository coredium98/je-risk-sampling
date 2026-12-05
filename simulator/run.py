"""Replay the unseen 2024 ledger and record delayed audit outcomes."""

import logging
import math
import os
import time
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from jerisk.data.download import fetch_dib, load_ledger
from jerisk.data.split import split_by_year
from simulator import generator
from simulator.drift import inject_manipulation

logger = logging.getLogger(__name__)


def _attempts(timeout_s):
    deadline = time.monotonic() + timeout_s
    backoff = 1
    while (remaining := deadline - time.monotonic()) > 0:
        yield remaining
        time.sleep(max(0, min(backoff, deadline - time.monotonic())))
        backoff = min(2 * backoff, 30)


def wait_for_api(url, timeout_s=300):
    with httpx.Client() as client:
        for remaining in _attempts(timeout_s):
            try:
                response = client.get(url.rstrip("/") + "/health", timeout=min(5, remaining))
                body = response.json() if response.is_success else None
                if isinstance(body, dict) and body.get("status") == "ready":
                    return
            except (httpx.TransportError, ValueError):
                continue
    raise TimeoutError("model API did not become ready")


def _send_score(client, payload, timeout_s=300):
    posting_id = payload["posting_id"]
    for remaining in _attempts(timeout_s):
        sent_at = datetime.now(UTC)
        try:
            response = client.post("/score", json=payload, timeout=min(30, remaining))
        except httpx.TransportError as exc:
            logger.warning("Retrying %s after transport error: %s", posting_id, exc)
            continue
        if response.is_server_error:
            logger.warning("Retrying %s after HTTP %s", posting_id, response.status_code)
            continue
        return response, sent_at
    raise TimeoutError(f"scoring retry deadline reached for {posting_id}")


class DriftToggle:
    def __init__(self, default, path):
        if default not in (True, False, "on", "off"):
            raise ValueError("drift must be on or off")
        self.default = default in (True, "on")
        self.path = path
        self.next_read = 0
        self.enabled = self.default

    def read(self):
        now = time.monotonic()
        if now >= self.next_read:
            try:
                setting = self.path.read_text().strip().lower()
            except FileNotFoundError:
                self.enabled = self.default
            except (OSError, UnicodeError) as exc:
                logger.warning("Cannot read %s; keeping drift=%s: %s", self.path, self.enabled, exc)
            else:
                if setting in {"on", "off"}:
                    self.enabled = setting == "on"
                else:
                    logger.warning(
                        "Invalid drift value %r; keeping drift=%s", setting, self.enabled
                    )
            self.next_read = now + 60
        return self.enabled


def score_payload(entry):
    first = entry.iloc[0]
    return {
        "posting_id": first.posting_id,
        "posting_date": first.posting_date.date().isoformat(),
        "document_date": first.document_date.date().isoformat(),
        "entered_date": first.entered_date.isoformat(),
        "user": first.user,
        "text": "" if pd.isna(first.text) else first.text,
        "lines": [
            {
                "gl_account": row.gl_account,
                "amount": f"{row.amount:.2f}",
                "cd_flag": row.cd_flag,
                "tax_rate": row.tax_rate,
            }
            for row in entry.itertuples(index=False)
        ],
    }


def ground_truth_row(entry, sent_at, delay):
    return {
        "posting_id": entry.posting_id.iloc[0],
        "label": int(entry.label.max()),
        "marking": int(entry.marking.max()),
        "is_injected": int(entry.is_injected.iloc[0]),
        "sent_at": sent_at,
        "released_at": sent_at + timedelta(seconds=delay),
    }


def _validate_source(source, drift):
    if source not in ("generator", "manipulation"):
        raise ValueError(f"unknown DRIFT_SOURCE {source!r}: expected manipulation or generator")
    if source == "generator" and drift != "on":
        raise ValueError("DRIFT_SOURCE=generator requires DRIFT=on")


def replay(
    stream,
    api_url,
    rate,
    drift,
    *,
    engine=None,
    delay=180,
    seed=42,
    share=0.3,
    control=Path("/control/drift"),
    source="manipulation",
):
    _validate_source(source, drift)
    if not math.isfinite(rate) or rate <= 0 or delay < 0:
        raise ValueError("rate must be positive and finite and delay nonnegative")
    if source == "generator":
        toggle = None
        population = stream
    else:
        toggle = DriftToggle(drift, control)
        population = inject_manipulation(stream, share, np.random.default_rng(seed))
    ordered = population.sort_values("posting_date", kind="stable")
    insert = text("""
        INSERT INTO ground_truth (posting_id, label, marking, is_injected, sent_at, released_at)
        VALUES (:posting_id, :label, :marking, :is_injected, :sent_at, :released_at)
        ON CONFLICT (posting_id) DO NOTHING
    """)
    rejected = 0
    with ExitStack() as resources:
        client = resources.enter_context(httpx.Client(base_url=api_url, timeout=30))
        if engine is None:
            engine = create_engine(os.environ["JERISK_DATABASE_URL"])
            resources.callback(engine.dispose)
        with engine.connect() as connection:
            recorded = (
                connection.execute(text("SELECT posting_id FROM ground_truth")).scalars().all()
            )
        # groupby(sort=False) replays entries in order of first appearance, including date ties.
        schedule = pd.Index(ordered.posting_id.unique())
        last_recorded = schedule.get_indexer(recorded).max(initial=-1)
        pending = ordered[ordered.posting_id.isin(schedule[last_recorded + 1 :])]
        if pending.empty:
            return 0
        wait_for_api(api_url)
        next_send = time.monotonic()
        for _, entry in pending.groupby("posting_id", sort=False):
            if toggle is not None and not toggle.read() and entry.is_injected.iloc[0]:
                continue
            payload = score_payload(entry)
            time.sleep(max(0, next_send - time.monotonic()))
            next_send = time.monotonic() + 1 / rate
            response, sent_at = _send_score(client, payload)
            if response.is_client_error:
                rejected += 1
                logger.warning(
                    "Rejected %s: HTTP %s %s (rejected=%d)",
                    payload["posting_id"],
                    response.status_code,
                    response.text,
                    rejected,
                )
                continue
            response.raise_for_status()
            if response.json()["posting_id"] != payload["posting_id"]:
                raise ValueError("score response has a different posting_id")
            with engine.begin() as connection:
                connection.execute(insert, ground_truth_row(entry, sent_at, delay))
    return rejected


def main():
    source = os.getenv("DRIFT_SOURCE", "manipulation")
    drift = os.getenv("DRIFT", "off")
    _validate_source(source, drift)
    if source == "generator":
        stream = generator.load_batch()
    else:
        ledger = load_ledger(fetch_dib(Path.home() / ".cache/jerisk"))
        _, stream = split_by_year(ledger)
    replay(
        stream,
        os.environ.get("API_URL", "http://api:8000"),
        float(os.getenv("RATE_PER_SEC", "2")),
        drift,
        source=source,
        delay=int(os.getenv("LABEL_DELAY_SEC", "180")),
    )


if __name__ == "__main__":
    main()
