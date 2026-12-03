"""Build tests/fixtures/ledger_sample.csv from the full DIB CSV.

Usage: python tests/fixtures/make_fixture.py <path/to/journal_entries_4203.csv>

Samples whole entries (all lines of a sampled posting_id are kept) with seed 42: up to
PER_MARKING anomalous entries for each marking 1-8, topped up with normal entries to
TOTAL_ENTRIES.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TOTAL_ENTRIES = 3000
PER_MARKING = 12
OUT = Path(__file__).parent / "ledger_sample.csv"


def main(source: Path) -> None:
    df = pd.read_csv(source, sep=";", dtype={"posting_id": "string"})
    entries = df.groupby("posting_id", sort=False).agg(marking=("marking", "max"))
    rng = np.random.default_rng(SEED)

    chosen: list[str] = []
    for marking in range(1, 9):
        ids = entries.index[entries["marking"] == marking].to_numpy()
        take = min(PER_MARKING, len(ids))
        chosen.extend(rng.choice(ids, size=take, replace=False).tolist())

    normal = entries.index[entries["marking"] == 0].to_numpy()
    chosen.extend(rng.choice(normal, size=TOTAL_ENTRIES - len(chosen), replace=False).tolist())

    sample = df[df["posting_id"].isin(chosen)]  # keeps original file order
    sample.to_csv(OUT, sep=";", index=False)
    print(f"{sample['posting_id'].nunique()} entries, {len(sample)} lines -> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
