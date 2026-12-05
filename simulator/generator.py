"""Materialize and verify the normal-sales scenario from the DIB generator notebook."""

import gzip
import hashlib
import io
import json
import random
import runpy
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from jerisk.data.schema import TRAINING_COLUMNS, validate_ledger

DATA = Path(__file__).with_name("data")
NOTEBOOK = DATA / "synthetic_data_4203.ipynb.gz"
BATCH = DATA / "drift_batch.csv"
NOTEBOOK_SHA256 = "d7dd44f2faa6e04a0c58ec8a518a812af8a4e6fc8f9c9e6dc1202987826b127c"
BATCH_SHA256 = "e11c7db6f708344be673457455d9612220c6aae4441b2504eeab278175e4f5d2"


def _verified(path, digest, *, compressed=False):
    try:
        raw = path.read_bytes()
        if compressed:
            raw = gzip.decompress(raw)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"cannot read generator asset {path.name}: {exc}") from exc
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"generator asset {path.name}: checksum mismatch")
    return raw


def generate(seed=42, price_factor=3.09):
    """Run the notebook's definitions and its single-quantity sales factory offline."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        return _generate(seed, price_factor)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _generate(seed, price_factor):
    cells = json.loads(_verified(NOTEBOOK, NOTEBOOK_SHA256, compressed=True))["cells"]

    def run_cells(indices, initial=None):
        source = "\n\n".join("".join(cells[index]["source"]) for index in indices)
        # pandas 3.1 deprecated this accessor; preserve the upstream weekday calculation.
        source = source.replace(".dt.weekday", ".dt.day_of_week")
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "dib_generator.py"
            script.write_text(source, encoding="utf-8")
            return runpy.run_path(str(script), init_globals=initial)

    ns = run_cells((1, 3, 5, 7, 9, 11, 13, 16, 22, 24))
    ns["set_seed"](seed)
    ns["PRICE_DRIFT"][2024] = price_factor
    # Restate cell 27 (df3 single-quantity sales) with a fresh draw. Keep c_1 as
    # the batch-local start to preserve the published gen- IDs and replay checkpoints.
    calendar = ns["make_time"](
        2024, {i: int(i < 5) for i in range(7)}, dict.fromkeys(range(1, 13), 1)
    )
    prices = {item: round(cost * 1.65, 2) for item, cost in ns["total_material_costs"].items()}
    sales = ns["sales_transaction"](
        calendar,
        "c_1",
        ["receivables", "revenue_19", "vat_19"],
        ["Alice", "Bob", "David", "Max"],
        0.19,
        prices,
        size=320,
        year=2024,
    )
    ns["journal_entries"] = ns["normalize_journal_entries"](sales)
    # Upstream initial labels before any anomaly intervention.
    ns = run_cells((54, 55, 61), ns)
    batch = ns["journal_entries"][[*TRAINING_COLUMNS, "label", "marking"]].copy()
    batch["gl_account"] = batch.gl_account.astype(int)
    identity = hashlib.sha256(batch.to_csv(index=False).encode()).hexdigest()
    batch["posting_id"] = "gen-" + identity + "-" + batch.posting_id
    validate_ledger(batch, mode="training")
    return batch


def load_batch(*, notebook=NOTEBOOK, batch=BATCH):
    _verified(notebook, NOTEBOOK_SHA256, compressed=True)
    raw = _verified(batch, BATCH_SHA256)
    entries = pd.read_csv(
        io.BytesIO(raw), parse_dates=["posting_date", "document_date", "entered_date"]
    )
    validate_ledger(entries, mode="training")
    if not entries.posting_id.str.fullmatch(r"gen-[0-9a-f]{64}-c_[1-9][0-9]*").all():
        raise ValueError("generator posting ID outside reserved namespace")
    return entries.assign(is_injected=0)


if __name__ == "__main__":
    BATCH.write_bytes(generate().to_csv(index=False).encode())
