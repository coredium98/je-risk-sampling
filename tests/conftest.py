from pathlib import Path

import pandas as pd
import pytest

from jerisk.data.download import load_ledger

FIXTURE = Path(__file__).parent / "fixtures" / "ledger_sample.csv"


@pytest.fixture(scope="session")
def sample_ledger() -> pd.DataFrame:
    return load_ledger(FIXTURE)
