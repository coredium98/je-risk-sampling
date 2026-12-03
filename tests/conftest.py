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
    from jerisk.data.split import holdout_split, split_by_year
    from jerisk.features.build import fit_reference

    train, _holdout, _hash = holdout_split(split_by_year(sample_ledger)[0])
    return fit_reference(train)


@pytest.fixture(scope="session")
def prefect_harness():
    """Temporary Prefect API and database for tests that run a Prefect flow."""
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield
