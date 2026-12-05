"""Write the feature tables the Evidently tests read (``monitoring/tests/fixtures``).

The ``monitoring`` image cannot import ``jerisk`` (it runs pandas 2), so its tests read feature
tables built here by the jerisk side, exactly as the monitoring flow builds them:

- ``reference.csv``: the reference bundle's feature table of a model fitted on the 2023
  training part of ``ledger_sample.csv`` (LightGBM, tiers RT, 50 trees, seed 42);
- ``clean.csv``: the features of 450 entries of the 2024 stream, as that model sees them;
- ``injected.csv``: 200 of those entries plus the simulator's injected manipulation at a 60%
  share (``simulator.drift.inject_manipulation``, seed 1), 500 entries in all;
- ``calibration.csv`` and ``calibration_windows.json``: the drift-share calibration of that
  model (``jerisk.monitoring.flow.prepare_calibration``): the label-0 entries of the holdout's
  calibration half with their ``posting_id``, and the 200 windows of 300 posting ids;
- ``columns.json``: the numerical and categorical columns (``feature_kinds``) and the
  indicator columns, as ``jerisk.monitoring.flow`` stores them with the reference: the
  categorical columns that ``jerisk.features.build.indicator_columns`` declares.

Run from the repository root: ``python tests/fixtures/make_monitoring_fixture.py``.
``tests/test_monitoring_metrics.py`` fails when the committed files differ from this output.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # the simulator package lives at the repository root

from jerisk.data.download import load_ledger
from jerisk.data.schema import TRAINING_COLUMNS
from jerisk.data.split import holdout_split, split_by_year
from jerisk.features.build import indicator_columns
from jerisk.monitoring.flow import prepare_calibration
from jerisk.monitoring.metrics import feature_kinds
from jerisk.registry import build_reference_bundle
from jerisk.training.risk_model import fit_risk_model
from simulator.drift import inject_manipulation

LEDGER = ROOT / "tests" / "fixtures" / "ledger_sample.csv"
FIXTURE_DIR = ROOT / "monitoring" / "tests" / "fixtures"
CLEAN_ENTRIES = 450
INJECTED_BASE = 200
INJECTED_SHARE = 0.6


def monitoring_fixture_frames() -> tuple[dict[str, pd.DataFrame], dict, list[list[str]]]:
    lines = load_ledger(LEDGER)
    lines_2023, lines_2024 = split_by_year(lines)
    train, holdout, _ = holdout_split(lines_2023)
    model = fit_risk_model(train, "lgbm", "RT", {"n_estimators": 50}, seed=42)
    reference = build_reference_bundle(train, holdout, model).reference_features

    ids = np.asarray(sorted(lines_2024["posting_id"].unique()), dtype=object)
    chosen = np.random.default_rng(0).permutation(ids)[:CLEAN_ENTRIES]
    clean_lines = lines_2024[lines_2024["posting_id"].isin(chosen)]
    base = clean_lines[clean_lines["posting_id"].isin(chosen[:INJECTED_BASE])]
    injected_lines = inject_manipulation(base, INJECTED_SHARE, np.random.default_rng(1))

    frames = {
        "reference": reference,
        "clean": model.features(clean_lines[list(TRAINING_COLUMNS)]),
        "injected": model.features(injected_lines[list(TRAINING_COLUMNS)]),
    }
    calibration = prepare_calibration(model, holdout)
    frames["calibration"] = calibration.features.rename_axis("posting_id").reset_index()
    numerical, categorical = feature_kinds(reference)
    declared = set(indicator_columns(model.reference, set(model.tiers)))
    kinds = {
        "numerical": numerical,
        "categorical": categorical,
        "indicator": [c for c in categorical if c in declared],
    }
    return frames, kinds, calibration.windows


def main() -> None:
    frames, kinds, windows = monitoring_fixture_frames()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.reset_index(drop=True).to_csv(FIXTURE_DIR / f"{name}.csv", index=False)
    (FIXTURE_DIR / "columns.json").write_text(json.dumps(kinds, indent=2) + "\n")
    (FIXTURE_DIR / "calibration_windows.json").write_text(json.dumps(windows) + "\n")


if __name__ == "__main__":
    main()
