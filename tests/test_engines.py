"""How jaxgsa finds a compiled engine, with stand-ins for its module."""

import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from _blood_support import needs_blood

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


def _python(code: str) -> None:
    """Run ``code`` in a new process, where a warning is an error."""
    subprocess.run([sys.executable, "-W", "error", "-c", code], check=True)


@pytest.mark.parametrize(
    "error",
    ["ModuleNotFoundError('x')", "OSError('wrong architecture')", "ImportError('old CPU')"],
)
def test_import_jaxgsa_works_without_the_engine(error):
    """The import is silent, JAX works, and the engine still gives the original reason."""
    _python(f"""
import sys

class Broken:
    def find_spec(self, name, path=None, target=None):
        if name == "jaxgsa._engines.blood":
            raise {error}

sys.meta_path.insert(0, Broken())
import jaxgsa
import numpy as np

problem = jaxgsa.Problem.from_dict({{"a": (0.0, 1.0), "b": (0.0, 1.0)}})
X = np.random.default_rng(0).random((100, 2))
jaxgsa.rank.analyze(problem, X, X[:, 0], verbose=False)
try:
    jaxgsa.rank.analyze(problem, X, X[:, 0], engine="blood", verbose=False)
except ImportError as error:
    assert str(error.__cause__) == str({error}), error
else:
    raise AssertionError("no error")
""")


def test_import_jaxgsa_does_not_set_up_jax():
    """A program can still choose the device and the precision after the import."""
    _python("import jaxgsa; from jax._src import xla_bridge; assert not xla_bridge._backends")


@needs_blood
def test_import_jaxgsa_loads_the_engine():
    _python("import sys, jaxgsa; assert 'jaxgsa._engines.blood' in sys.modules")


@needs_blood
@pytest.mark.skipif(sys.platform != "linux", reason="counts the threads with /proc")
@pytest.mark.parametrize("value", [None, "3"])
def test_the_library_starts_no_thread_when_it_loads(value):
    """The OpenBLAS copy in the Linux wheel would start one for each core."""
    path = engines.load_engine("blood", "test").__file__
    _python(f"""
import importlib.util, os
import numpy

if {value!r}:
    os.environ["OPENBLAS_NUM_THREADS"] = {value!r}
before = len(os.listdir("/proc/self/task"))
spec = importlib.util.spec_from_file_location("blood", {path!r})
blood = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blood)
assert len(os.listdir("/proc/self/task")) == before
assert os.environ.get("OPENBLAS_NUM_THREADS") == {value!r}
assert blood._LIB.scipy_openblas_get_num_threads() == 1
""")


@pytest.mark.parametrize(
    ("bits", "missing"),
    [(0x20001128, None), (0x108, "avx2, f16c, fma"), (0, "avx2, bmi1, bmi2, f16c, fma")],
)
def test_the_windows_loader_checks_the_processor(monkeypatch, bits, missing):
    """The real loader runs here with a stand-in for the library."""
    spec = importlib.util.find_spec("jaxgsa._engines.blood")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    library = MagicMock()
    library.jaxgsa_cpu_features.return_value = bits
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "add_dll_directory", lambda folder: folder, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: library)
    monkeypatch.setattr(Path, "exists", lambda self: self.name == "jaxgsa_blood.dll")
    if missing is None:
        spec.loader.exec_module(module)
    else:
        with pytest.raises(ImportError, match=f"this one has no {missing}"):
            spec.loader.exec_module(module)
