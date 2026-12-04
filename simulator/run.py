"""Replay the unseen 2024 ledger and record delayed audit outcomes."""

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
from simulator.drift import inject_manipulation


def wait_for_api(url, timeout_s=300):
    deadline = time.monotonic() + timeout_s
    backoff = 1
    with httpx.Client() as client:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                response = client.get(url.rstrip("/") + "/health", timeout=min(5, remaining))
                body = response.json() if response.is_success else None
                if isinstance(body, dict) and body.get("status") == "ready":
                    return
            except (httpx.TransportError, ValueError):
                pass
            time.sleep(max(0, min(backoff, deadline - time.monotonic())))
            backoff = min(2 * backoff, 30)
    raise TimeoutError("model API did not become ready")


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
            else:
                if setting not in {"on", "off"}:
                    raise ValueError("drift control must contain on or off")
                self.enabled = setting == "on"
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
):
    if not math.isfinite(rate) or rate <= 0 or delay < 0:
        raise ValueError("rate must be positive and finite and delay nonnegative")
    toggle = DriftToggle(drift, control)
    population = inject_manipulation(stream, share, np.random.default_rng(seed))
    ordered = population.sort_values("posting_date", kind="stable")
    insert = text("""
        INSERT INTO ground_truth (posting_id, label, marking, is_injected, sent_at, released_at)
        VALUES (:posting_id, :label, :marking, :is_injected, :sent_at, :released_at)
        ON CONFLICT (posting_id) DO NOTHING
    """)
    wait_for_api(api_url)
    next_send = time.monotonic()
    with ExitStack() as resources:
        client = resources.enter_context(httpx.Client(base_url=api_url, timeout=30))
        if engine is None:
            engine = create_engine(os.environ["JERISK_DATABASE_URL"])
            resources.callback(engine.dispose)
        for _, entry in ordered.groupby("posting_id", sort=False):
            if not toggle.read() and entry.is_injected.iloc[0]:
                continue
            payload = score_payload(entry)
            time.sleep(max(0, next_send - time.monotonic()))
            next_send = time.monotonic() + 1 / rate
            sent_at = datetime.now(UTC)
            response = client.post("/score", json=payload)
            response.raise_for_status()
            if response.json()["posting_id"] != payload["posting_id"]:
                raise ValueError("score response has a different posting_id")
            with engine.begin() as connection:
                connection.execute(insert, ground_truth_row(entry, sent_at, delay))


def main():
    ledger = load_ledger(fetch_dib(Path.home() / ".cache/jerisk"))
    _, stream = split_by_year(ledger)
    replay(
        stream,
        os.environ.get("API_URL", "http://api:8000"),
        float(os.getenv("RATE_PER_SEC", "2")),
        os.getenv("DRIFT", "off"),
        delay=int(os.getenv("LABEL_DELAY_SEC", "180")),
    )


if __name__ == "__main__":
    main()
