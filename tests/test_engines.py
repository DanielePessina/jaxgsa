"""How jaxgsa finds its compiled engine, with stand-ins for the module."""

import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from _engine_support import RUST, needs_rust

from jaxgsa._core import engines
from jaxgsa._engines import _loader


def _raise(error: Exception) -> None:
    raise error


def test_a_missing_engine_says_where_it_comes_from(monkeypatch):
    monkeypatch.setattr(engines, "import_module", lambda name: _raise(ModuleNotFoundError("x")))
    message = (
        r"^jaxgsa\.rank\.analyze: .*no compiled engine 'rust'\. .*"
        "wheels on PyPI for macOS .* Linux .* Windows"
    )
    with pytest.raises(ImportError, match=message):
        engines.load_engine("jaxgsa.rank.analyze")


@pytest.mark.parametrize(
    "error", [OSError("wrong architecture"), AttributeError("no symbol gsa_ot")], ids=str
)
def test_an_engine_that_does_not_load_says_why(monkeypatch, error):
    monkeypatch.setattr(engines, "import_module", lambda name: _raise(error))
    with pytest.raises(ImportError, match=f"engine='rust' does not load: {error}"):
        engines.load_engine("jaxgsa.rank.analyze")


def test_an_engine_that_works_is_returned(monkeypatch):
    modules = {"jaxgsa._engines.rust": SimpleNamespace()}
    monkeypatch.setattr(engines, "import_module", modules.__getitem__)
    assert engines.load_engine("jaxgsa.rank.analyze") is modules["jaxgsa._engines.rust"]


def test_a_missing_library_is_named(tmp_path):
    path = _loader.library_path(tmp_path)
    assert "jaxgsa_rust" in path.name
    with pytest.raises(ModuleNotFoundError, match=f"^{path.name} is not part of this"):
        _loader.load_library(path)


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
        if name == "jaxgsa._engines.rust":
            raise {error}

sys.meta_path.insert(0, Broken())
import jaxgsa
import numpy as np

problem = jaxgsa.Problem.from_dict({{"a": (0.0, 1.0), "b": (0.0, 1.0)}})
X = np.random.default_rng(0).random((100, 2))
jaxgsa.rank.analyze(problem, X, X[:, 0], verbose=False)
try:
    jaxgsa.rank.analyze(problem, X, X[:, 0], engine="rust", verbose=False)
except ImportError as error:
    assert str(error.__cause__) == str({error}), error
else:
    raise AssertionError("no error")
""")


def test_import_jaxgsa_does_not_set_up_jax():
    """A program can still choose the device and the precision after the import."""
    _python("import jaxgsa; from jax._src import xla_bridge; assert not xla_bridge._backends")


@needs_rust
def test_import_jaxgsa_loads_the_engine():
    _python("import sys, jaxgsa; assert 'jaxgsa._engines.rust' in sys.modules")


@needs_rust
@pytest.mark.skipif(sys.platform != "linux", reason="counts the threads with /proc")
@pytest.mark.parametrize("value", [None, "3"])
def test_the_library_starts_no_thread_when_it_loads(value):
    """The OpenBLAS copy next to the Linux library would start one for each core.

    The new process runs the loader by itself: ``import jaxgsa`` starts threads of its own.
    """
    library = RUST._LIBRARY
    _python(f"""
import importlib.util, os, sys
from pathlib import Path

if {value!r}:
    os.environ["OPENBLAS_NUM_THREADS"] = {value!r}
before = len(os.listdir("/proc/self/task"))
spec = importlib.util.spec_from_file_location("loader", {_loader.__file__!r})
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
library = loader.load_library(Path({str(library)!r}))
assert "jaxgsa" not in sys.modules and "jax" not in sys.modules
assert len(os.listdir("/proc/self/task")) == before
assert os.environ.get("OPENBLAS_NUM_THREADS") == {value!r}
assert library.scipy_openblas_get_num_threads() == 1
""")


@pytest.mark.parametrize(
    ("bits", "missing"),
    [(0x20001128, None), (0x108, "avx2, f16c, fma"), (0, "avx2, bmi1, bmi2, f16c, fma")],
)
def test_the_windows_loader_checks_the_processor(monkeypatch, bits, missing):
    """The real loader runs here with a stand-in for the library."""
    spec = importlib.util.find_spec("jaxgsa._engines.rust")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    library = MagicMock()
    library.jaxgsa_cpu_features.return_value = bits
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "add_dll_directory", lambda folder: folder, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: library)
    monkeypatch.setattr(Path, "exists", lambda self: self.name == "jaxgsa_rust.dll")
    if missing is None:
        spec.loader.exec_module(module)
        assert module._LIB is library
    else:
        with pytest.raises(ImportError, match=f"this one has no {missing}"):
            spec.loader.exec_module(module)


@needs_rust
@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system cannot fork")
def test_a_fork_after_a_kernel_gets_an_error():
    """The threads of the engine do not exist in a fork, which would wait for them forever."""
    _python("""
import os, warnings
from jaxgsa._core.engines import load_engine

warnings.simplefilter("ignore")  # Python and JAX can warn about the fork
engine = load_engine("test")
engine.draw_rows(0, 2, 10)
child = os.fork()
if child == 0:
    try:
        engine.draw_rows(0, 2, 10)
    except RuntimeError as error:
        os._exit(0 if "'spawn'" in str(error) else 1)
    os._exit(2)
assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
""")


@needs_rust
def test_a_failed_memory_request_raises_memory_error():
    """The kernel asks for 700 TB here, more than any process can have."""
    zeros = [np.zeros(shape) for shape in ((1, 1), (1, 40_000), (1, 1))]
    with pytest.raises(MemoryError, match="'pawn' of engine='rust'"):
        RUST.pawn(*zeros, n_classes=2**31 - 1, statistic="max")
