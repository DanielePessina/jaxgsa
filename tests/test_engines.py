"""How jaxgsa finds a compiled engine, with stand-ins for its module."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from jaxgsa._core import engines


def _raise(error: Exception) -> None:
    raise error


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ModuleNotFoundError("x"), r"^jaxgsa\.rank\.analyze: .*no compiled engine 'blood'.*macOS"),
        (OSError("wrong architecture"), r"engine='blood' does not load: wrong architecture"),
        (AttributeError("no symbol gsa_ot"), r"does not load: no symbol gsa_ot"),
    ],
)
def test_an_engine_that_cannot_run_says_why(monkeypatch, error, message):
    monkeypatch.setattr(engines, "import_module", lambda name: _raise(error))
    with pytest.raises(ImportError, match=message):
        engines.load_engine("blood", "jaxgsa.rank.analyze")


def test_an_engine_that_works_is_returned(monkeypatch):
    module = SimpleNamespace()
    monkeypatch.setattr(engines, "import_module", lambda name: module)
    assert engines.load_engine("blood", "jaxgsa.rank.analyze") is module


def test_import_jaxgsa_does_not_load_the_engine():
    code = (
        "import sys, jaxgsa; assert not any(m.startswith('jaxgsa._engines') for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
