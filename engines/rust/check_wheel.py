"""Check the files of a jaxgsa wheel with compiled engines, and print their sizes.

Usage: ``python engines/rust/check_wheel.py FOLDER TAG [ENGINE ...]``. ``FOLDER`` holds one wheel,
``TAG`` is its platform tag and the engines are those that it must contain, for example
``dist macosx_15_0_arm64 blood rust``. The pure wheel has the tag ``any`` and no engine. Needs the
standard library only.
"""

import re
import sys
import zipfile
from pathlib import Path

PACKAGE = "jaxgsa/_engines/"
ENGINES = ("blood", "rust")
# The libraries by the first part of the tag. ``{}`` is the name of the engine.
LIBRARIES = {
    "macosx": {"libjaxgsa_{}.dylib"},
    "manylinux": {"libjaxgsa_{}.so", "libscipy_openblas.so"},
    "win": {"jaxgsa_{}.dll", "scipy_openblas.dll"},
}
LICENCES = {
    "blood": {"Blood-LICENSE", "Blood-THIRD-PARTY-NOTICES.md", "Blood-UNICODE-LICENSE.txt"},
    "rust": {"Rust-engine-LICENSE.txt"},
}
# The licences of what comes with the libraries of a system.
MORE_LICENCES = {
    "macosx": set(),
    "manylinux": {"OpenBLAS-LICENSE.txt", "Zig-LICENSE.txt"},
    "win": {"OpenBLAS-LICENSE.txt"},
}


def expected_files(tag: str, engines: list[str]) -> set[str]:
    """Return every file that the wheel must have below ``jaxgsa/_engines``.

    Args:
        tag: Platform tag of the wheel.
        engines: Engines that the wheel must contain.
    """
    files = {"__init__.py", "_adapters.py", "_loader.py", *(f"{e}/__init__.py" for e in ENGINES)}
    for engine in engines:
        system = tag.split("_")[0]
        files |= {f"{engine}/{name.format(engine)}" for name in LIBRARIES[system]}
        files |= {f"{engine}/licenses/{name}" for name in LICENCES[engine] | MORE_LICENCES[system]}
    return {PACKAGE + name for name in files}


def needed_glibc(library: bytes) -> tuple[int, ...]:
    """Return the newest version of glibc that a Linux library asks for."""
    versions = re.findall(rb"GLIBC_(\d+(?:\.\d+)+)\0", library)
    return max((tuple(map(int, version.split(b"."))) for version in versions), default=())


def check(folder: Path, tag: str, engines: list[str]) -> None:
    """Raise an error unless ``folder`` holds one wheel with exactly these engines.

    Args:
        folder: Folder with the wheel.
        tag: Platform tag that the wheel must have.
        engines: Engines that the wheel must contain.

    Raises:
        ValueError: If a file is missing, empty, unexpected or needs a newer system than the tag.
    """
    (path,) = folder.glob("*.whl")
    if not re.fullmatch(rf"jaxgsa-[^-]+-py3-none-{re.escape(tag)}\.whl", path.name):
        raise ValueError(f"{path.name} does not have the tag {tag}")
    with zipfile.ZipFile(path) as wheel:
        entries = [entry for entry in wheel.infolist() if entry.filename.startswith(PACKAGE)]
        (metadata,) = (n for n in wheel.namelist() if n.endswith(".dist-info/WHEEL"))
        settings = wheel.read(metadata).decode().splitlines()
        libraries = {e.filename: wheel.read(e) for e in entries if e.filename.endswith(".so")}
    for line in (f"Tag: py3-none-{tag}", f"Root-Is-Purelib: {str(not engines).lower()}"):
        if line not in settings:
            raise ValueError(f"no line {line!r} in {settings}")

    names, wanted = [entry.filename for entry in entries], expected_files(tag, engines)
    if sorted(names) != sorted(wanted):
        missing, more = sorted(wanted - set(names)), sorted(set(names) - wanted)
        raise ValueError(f"missing: {missing}, unexpected: {more}, or a file is there twice")
    if empty := [entry.filename for entry in entries if not entry.file_size]:
        raise ValueError(f"empty: {empty}")
    if glibc := re.match(r"manylinux_(\d+)_(\d+)_", tag):
        for name, library in libraries.items():
            if (needed := needed_glibc(library)) > tuple(map(int, glibc.groups())):
                raise ValueError(f"{name} needs glibc {needed}, which is newer than {tag}")

    print(f"{path.name}: {path.stat().st_size:,} bytes")
    print(f"{'bytes':>12} {'in the wheel':>12}")
    for entry in entries:
        print(f"{entry.file_size:12,} {entry.compress_size:12,} {entry.filename}")
    for engine in engines:
        own = [entry for entry in entries if entry.filename.startswith(f"{PACKAGE}{engine}/")]
        full, packed = sum(e.file_size for e in own), sum(e.compress_size for e in own)
        print(f"{full:12,} {packed:12,} the whole engine {engine!r}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
