from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jerisk import bootstrap


@pytest.fixture
def services(monkeypatch):
    client = Mock()
    monkeypatch.setattr(bootstrap.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(bootstrap, "code_digest", lambda: "current")
    deploy = Mock()
    deploy.return_value.state.is_completed.return_value = True
    monkeypatch.setattr(bootstrap, "run_deployment", deploy)
    load = Mock()
    load.return_value.predict.side_effect = lambda lines: (
        lines[["posting_id"]].drop_duplicates().assign(score=0.5)
    )
    monkeypatch.setattr(bootstrap.mlflow.pyfunc, "load_model", load)
    return client, deploy, load


def production(client, initial_digest, final_digest="current"):
    client.search_registered_models.return_value = [object()] if initial_digest is not None else []
    client.get_registered_model.return_value.aliases = {"production": "1"}
    client.get_model_version.return_value = SimpleNamespace(version="1", run_id="before")
    client.get_model_version_by_alias.return_value = SimpleNamespace(version="3", run_id="after")
    runs = {
        run_id: SimpleNamespace(data=SimpleNamespace(tags={"code_digest": digest}))
        for run_id, digest in [("before", initial_digest), ("after", final_digest)]
    }
    client.get_run.side_effect = runs.__getitem__


@pytest.mark.parametrize(
    ("initial_digest", "message", "version"),
    [
        (None, "training: production alias missing", "3"),
        ("current", "je-risk v1 already in production; smoke score ok", "1"),
        ("old", "retraining: production code differed", "3"),
    ],
)
def test_bootstrap_selects_and_smokes_production(
    services, capsys, initial_digest, message, version
):
    client, deploy, load = services
    production(client, initial_digest)
    bootstrap.main()
    if initial_digest == "current":
        deploy.assert_not_called()
    else:
        deploy.assert_called_once_with("training_flow/training")
        client.get_model_version_by_alias.assert_called_once_with("je-risk", "production")
    load.assert_called_once_with(f"models:/je-risk/{version}")
    load.return_value.predict.assert_called_once()
    assert message in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("completed", [False, True])
def test_unsuccessful_recovery_never_loads_a_model(services, completed):
    client, deploy, load = services
    production(client, "old", final_digest="old")
    deploy.return_value.state.is_completed.return_value = completed
    message = "still differs" if completed else "Training did not complete"
    with pytest.raises(RuntimeError, match=message):
        bootstrap.main()
    deploy.assert_called_once_with("training_flow/training")
    load.assert_not_called()
