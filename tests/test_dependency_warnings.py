"""Sentinels for the single third-party warning filtered in ``pyproject.toml``."""

import subprocess
import sys
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
MESSAGE = "Any type hint is inferred as AnyType"


def _configured_filters() -> list[str]:
    config = tomllib.loads(PYPROJECT.read_text())
    return config["tool"]["pytest"]["ini_options"]["filterwarnings"]


def _import_pyfunc(setup: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-W", "error", "-c", f"{setup}import mlflow.pyfunc"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_mlflow_pyfunc_import_still_warns():
    """When this test fails, read the subprocess stderr before acting.

    If the import now succeeds or the AnyType warning is gone, MLflow fixed it: remove the
    pyproject filter and this test. If another warning appears instead, it is a new dependency
    warning to investigate; do not remove the filter for that reason.
    """
    result = _import_pyfunc()
    assert result.returncode != 0
    assert "UserWarning" in result.stderr and MESSAGE in result.stderr


def test_the_filter_is_exactly_sufficient():
    """``-W error`` plus only the configured ignore lets ``mlflow.pyfunc`` import."""
    ignores = [f for f in _configured_filters() if f.startswith("ignore:")]
    assert len(ignores) == 1
    action, message, category, module = ignores[0].split(":")
    assert (category, module) == ("UserWarning", "mlflow.types.type_hints")
    # Same regex semantics as pytest's ini filterwarnings (message and module are regexes).
    setup = (
        "import warnings; "
        f"warnings.filterwarnings({action!r}, message={message!r}, "
        f"category=UserWarning, module={module!r}); "
    )
    result = _import_pyfunc(setup)
    assert result.returncode == 0, result.stderr
