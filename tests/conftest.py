from pathlib import Path

import pandas as pd
import pytest

from jerisk.data.download import load_ledger

FIXTURE = Path(__file__).parent / "fixtures" / "ledger_sample.csv"


@pytest.fixture(scope="session")
def sample_ledger() -> pd.DataFrame:
    return load_ledger(FIXTURE)


@pytest.fixture(scope="session")
def ref(sample_ledger: pd.DataFrame):
    from jerisk.data.split import split_by_year
    from jerisk.features.build import fit_reference

    return fit_reference(split_by_year(sample_ledger)[0])
