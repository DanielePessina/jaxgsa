"""Which files of the compiled engines go into a wheel, with stand-ins for the built files.

No test here needs Rust or the network.
"""

import importlib.util
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

HOOK = Path(__file__).parents[1] / "engines/hatch_build.py"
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


@pytest.fixture
def check_wheel(monkeypatch):
    """Load the check of a built wheel. Its folder is no package."""
    folder = HOOK.parent / "rust"
    if not folder.is_dir():
        pytest.skip("the source distribution has no Rust engine")
    monkeypatch.syspath_prepend(folder)
    for name in ("check_wheel", "notices"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("check_wheel")
    for name in ("check_wheel", "notices"):
        sys.modules.pop(name, None)


def _metadata(root: Path) -> dict:
    """What cargo tells about an engine that needs ``one``, which needs ``two``."""
    links = {
        "engine": [("one", None), ("builder", "build"), ("tester", "dev")],
        "one": [("two", None)],
        "builder": [("deep", None)],
    }
    _add(root, "one/LICENSE-MIT", "one/license-apache", "one/src/lib.rs", "one/README.md")
    _add(root, "two/COPYING", "two/NOTICE.txt", "two/LICENSES/Zlib.txt", "two/legal/text.txt")
    names = ["two", "one", "engine", "builder", "tester", "deep"]
    packages = [
        {
            "id": name,
            "name": name,
            "version": "1.2.3",
            "license": None if name == "two" else "MIT",
            "license_file": "legal/text.txt" if name == "two" else None,
            "manifest_path": str(root / name / "Cargo.toml"),
        }
        for name in names
    ]
    nodes = [
        {
            "id": name,
            "deps": [{"pkg": p, "dep_kinds": [{"kind": k}]} for p, k in links.get(name, [])],
        }
        for name in names
    ]
    return {"packages": packages, "resolve": {"root": "engine", "nodes": nodes}}


def test_the_licences_are_those_of_the_crates_that_the_engine_links(check_wheel, tmp_path):
    crates = check_wheel.notices.crates_of(_metadata(tmp_path))
    assert [(crate.place, crate.files) for crate in crates] == [
        ("crates/one-1.2.3", ("LICENSE-MIT", "license-apache")),
        ("crates/two-1.2.3", ("COPYING", "LICENSES/Zlib.txt", "NOTICE.txt", "legal/text.txt")),
    ]
    text = check_wheel.notices.notice_text("rustc 1.0", crates)
    assert "rustc 1.0" in text
    assert all(
        name in text for name in check_wheel.notices.notice_files(crates) - {"Rust-NOTICE.txt"}
    )


def test_a_crate_without_a_licence_file_stops_the_build(check_wheel, tmp_path):
    metadata = _metadata(tmp_path)
    for path in (tmp_path / "one").glob("[Ll]*"):
        path.unlink()
    with pytest.raises(ValueError, match=r"one 1\.2\.3 has no licence file"):
        check_wheel.notices.crates_of(metadata)


# The first bytes of a library for each tag, up to the number of the processor.
HEADERS = {
    "macosx_15_0_arm64": bytes.fromhex("cffaedfe 0c000001"),
    "manylinux_2_27_x86_64": b"\x7fELF" + bytes(14) + b"\x3e\0",
    "manylinux_2_27_aarch64": b"\x7fELF" + bytes(14) + b"\xb7\0",
    "win_amd64": b"MZ" + bytes(58) + b"\x40\0\0\0PE\0\0\x64\x86",
}


@pytest.mark.parametrize(("tag", "library", "openblas"), SYSTEMS)
def test_the_check_finds_a_wrong_wheel(check_wheel, tmp_path, tag, library, openblas):
    crates = check_wheel.notices.crates_of(_metadata(tmp_path))
    files = check_wheel.expected_files(tag, ["rust"], crates)
    for name in filter(None, (library.format("rust"), openblas)):
        assert f"jaxgsa/_engines/rust/{name}" in files

    def check(folder: str, *missing: str, header: bytes = HEADERS[tag]) -> None:
        (tmp_path / folder).mkdir()
        path = tmp_path / folder / f"jaxgsa-1-py3-none-{tag}.whl"
        with zipfile.ZipFile(path, "w") as wheel:
            settings = f"Tag: py3-none-{tag}\nRoot-Is-Purelib: false\n"
            wheel.writestr("jaxgsa-1.dist-info/WHEEL", settings)
            for name in files - {f"jaxgsa/_engines/rust/licenses/{name}" for name in missing}:
                wheel.writestr(name, header if "/licenses/" not in name else "text")
        check_wheel.check(path, tag, ["rust"], crates)

    check("whole")
    with pytest.raises(ValueError, match=r"crate two 1\.2\.3: COPYING\."):
        check("crate", "crates/two-1.2.3/COPYING")
    with pytest.raises(ValueError, match=r"missing: .*Rust-std-COPYRIGHT-library\.html"):
        check("std", "Rust-std-COPYRIGHT-library.html")
    for other in HEADERS.keys() - {tag}:
        with pytest.raises(ValueError, match=f"is not for the processor of {tag}"):
            check(other, header=HEADERS[other])
    assert check_wheel.rust_target(tag) in check_wheel.TARGETS.values()
