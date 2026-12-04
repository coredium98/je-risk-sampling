"""Sentinels for the single third-party warning filtered in ``pyproject.toml``."""

import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import pytest

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"
MESSAGE = "Any type hint is inferred as AnyType"
MODULE = "mlflow.types.type_hints"
FULL_MESSAGE = (
    f"{MESSAGE}, and MLflow doesn't validate the data for this type. "
    "Please use a more specific type hint to enable data validation."
)
IGNORE = (
    r"ignore:(\x1b\[[0-9;]*m)?Any type hint is inferred as AnyType, and MLflow doesn't validate "
    r"the data for this type\. Please use a more specific type hint to enable data validation\."
    r"(\x1b\[0m)?$:UserWarning:mlflow\.types\.type_hints$"
)
ANSI_MESSAGE = f"\x1b[1;33m{FULL_MESSAGE}\x1b[0m"


def _configured_filters() -> list[str]:
    config = tomllib.loads(PYPROJECT.read_text())
    return config["tool"]["pytest"]["ini_options"]["filterwarnings"]


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _ignore_setup() -> str:
    """Python code applying the configured ignore with pytest's ini semantics (regexes)."""
    action, message, category, module = IGNORE.split(":")
    return (
        "import warnings; "
        f"warnings.filterwarnings({action!r}, message={message!r}, "
        f"category={category}, module={module!r}); "
    )


def test_the_configured_filters_are_exactly_error_then_one_ignore():
    assert _configured_filters() == ["error", IGNORE]


def test_mlflow_pyfunc_import_still_warns():
    """When this test fails, read the subprocess stderr before acting.

    If the import now succeeds or the AnyType warning is gone, MLflow fixed it: remove the
    pyproject filter and this test. If another warning appears instead, it is a new dependency
    warning to investigate; do not remove the filter for that reason.
    """
    result = _run("import mlflow.pyfunc")
    assert result.returncode != 0
    assert "UserWarning" in result.stderr and MESSAGE in result.stderr


def test_the_filter_is_exactly_sufficient():
    """``-W error`` plus only the configured ignore lets ``mlflow.pyfunc`` import."""
    result = _run(_ignore_setup() + "import mlflow.pyfunc")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("message", [ANSI_MESSAGE, FULL_MESSAGE])
def test_the_configured_ignore_matches_the_known_message_in_process(message):
    # pytest applies the configured filters to this test: the ignored warning passes silently.
    warnings.warn_explicit(message, UserWarning, "type_hints.py", 1, module=MODULE)


@pytest.mark.parametrize(
    ("message", "module"),
    [
        ("another warning", MODULE),  # a different message from the same module
        (ANSI_MESSAGE, MODULE + "_extra"),  # end anchor on the module
        (ANSI_MESSAGE, "mlflowXtypesXtype_hints"),  # escaped dots
        (f"prefix {MESSAGE}", MODULE),  # message anchored at its start
        (f"{MESSAGE}; DIFFERENT diagnostic", MODULE),  # Codex's probe: same start, other text
        (f"{FULL_MESSAGE} More text.", MODULE),  # message anchored at its end
        (f"\x1b[1;33m{FULL_MESSAGE}\x1b[0m trailing", MODULE),  # nothing after the colour reset
    ],
)
def test_other_warnings_still_error(message, module):
    with pytest.raises(UserWarning):
        warnings.warn_explicit(message, UserWarning, "type_hints.py", 1, module=module)
