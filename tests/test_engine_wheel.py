"""Which files of the compiled engines go into a wheel, with stand-ins for the built files."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

HOOK = Path(__file__).parents[1] / "engines/blood/hatch_build.py"
# A platform tag, the library of an engine and the OpenBLAS copy next to it.
SYSTEMS = [
    ("macosx_15_0_arm64", "libjaxgsa_{}.dylib", None),
    ("manylinux_2_27_x86_64", "libjaxgsa_{}.so", "libscipy_openblas.so"),
    ("manylinux_2_27_aarch64", "libjaxgsa_{}.so", "libscipy_openblas.so"),
    ("win_amd64", "jaxgsa_{}.dll", "scipy_openblas.dll"),
]
LICENCES = {"blood": "engines/blood/licenses", "rust": "src/jaxgsa/_engines/rust/licenses"}


@pytest.fixture
def hook(monkeypatch):
    """Load the hook without Hatchling, which only a build installs."""
    interface = ModuleType("hatchling.builders.hooks.plugin.interface")
    interface.__dict__["BuildHookInterface"] = object
    parts = interface.__name__.split(".")
    for end in range(1, len(parts)):
        name = ".".join(parts[:end])
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    spec = importlib.util.spec_from_file_location("hatch_build", HOOK)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _add(root: Path, *files: str) -> None:
    for file in files:
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).touch()


@pytest.mark.parametrize("engines", [["blood"], ["rust"], ["blood", "rust"]], ids=str)
@pytest.mark.parametrize(("tag", "library", "openblas"), SYSTEMS)
def test_a_wheel_gets_every_engine_that_is_built(hook, tmp_path, tag, library, openblas, engines):
    wanted = {}
    for engine in LICENCES:
        folder = f"src/jaxgsa/_engines/{engine}"
        # Files of other systems, which a developer's computer can have.
        _add(tmp_path, f"{folder}/__init__.py", f"{folder}/x.dylib", f"{folder}/x.so")
        _add(tmp_path, f"{folder}/x.dll", f"{LICENCES[engine]}/LICENSE.txt")
        for path in (tmp_path / folder).glob(f"x{Path(library).suffix}"):
            path.unlink()
        if openblas:
            _add(tmp_path, f"{folder}/{openblas}")
        if engine in engines:
            _add(tmp_path, f"{folder}/{library.format(engine)}")
            for name in filter(None, (library.format(engine), openblas)):
                wanted[str(tmp_path / folder / name)] = f"jaxgsa/_engines/{engine}/{name}"
            licence = tmp_path / LICENCES[engine] / "LICENSE.txt"
            wanted[str(licence)] = f"jaxgsa/_engines/{engine}/licenses/LICENSE.txt"
    assert hook.engine_files(tmp_path, tag) == wanted


def test_a_build_without_an_engine_or_its_licences_stops(hook, tmp_path):
    with pytest.raises(ValueError, match="no compiled engine for win_amd64"):
        hook.engine_files(tmp_path, "win_amd64")
    _add(tmp_path, "src/jaxgsa/_engines/rust/jaxgsa_rust.dll")
    with pytest.raises(ValueError, match="'rust' has no licences"):
        hook.engine_files(tmp_path, "win_amd64")
