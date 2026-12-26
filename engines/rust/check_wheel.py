"""Check the files of a jaxgsa wheel with compiled engines, and print their sizes.

Usage: ``python engines/rust/check_wheel.py FOLDER TAG [ENGINE ...]``. ``FOLDER`` holds one wheel,
``TAG`` is its platform tag and the engines are those that it must contain, for example
``dist macosx_15_0_arm64 blood rust``. The pure wheel has the tag ``any`` and no engine. Needs the
standard library only, and Rust for a wheel with the Rust engine: ``Cargo.lock`` decides which
licences that wheel must have.
"""

import re
import sys
import zipfile
from pathlib import Path

import notices

PACKAGE = "jaxgsa/_engines/"
ENGINES = ("blood", "rust")
# The libraries by the first part of the tag. ``{}`` is the name of the engine.
LIBRARIES = {
    "macosx": {"libjaxgsa_{}.dylib"},
    "manylinux": {"libjaxgsa_{}.so", "libscipy_openblas.so"},
    "win": {"jaxgsa_{}.dll", "scipy_openblas.dll"},
}
BLOOD_LICENCES = {"Blood-LICENSE", "Blood-THIRD-PARTY-NOTICES.md", "Blood-UNICODE-LICENSE.txt"}
# The licences of what comes with the libraries of a system.
MORE_LICENCES = {
    "macosx": set(),
    "manylinux": {"OpenBLAS-LICENSE.txt", "Zig-LICENSE.txt"},
    "win": {"OpenBLAS-LICENSE.txt"},
}
# The target of Rust by the first and the last part of the tag.
TARGETS = {
    ("macosx", "arm64"): "aarch64-apple-darwin",
    ("manylinux", "x86_64"): "x86_64-unknown-linux-gnu",
    ("manylinux", "aarch64"): "aarch64-unknown-linux-gnu",
    ("win", "amd64"): "x86_64-pc-windows-msvc",
}
# The number of the processor in the header of a library, by the last part of the tag: two numbers
# of ELF, one of Mach-O and one of PE.
PROCESSORS = {"x86_64": 0x3E, "aarch64": 0xB7, "arm64": 0x0100000C, "amd64": 0x8664}


def rust_target(tag: str) -> str:
    """Return the target of Rust for a platform tag.

    Args:
        tag: Platform tag of a wheel, such as ``manylinux_2_27_x86_64``.

    Raises:
        ValueError: If there is no engine for this platform.
    """
    for (system, machine), target in TARGETS.items():
        if tag.startswith(f"{system}_") and tag.endswith(f"_{machine}"):
            return target
    raise ValueError(f"no Rust engine for the tag {tag}")


def linked_crates(tag: str) -> list[notices.Crate]:
    """Return the crates in the Rust engine for a platform tag.

    Args:
        tag: Platform tag of a wheel.
    """
    return notices.linked_crates(rust_target(tag))


def expected_files(tag: str, engines: list[str], crates: list[notices.Crate]) -> set[str]:
    """Return every file that the wheel must have below ``jaxgsa/_engines``.

    Args:
        tag: Platform tag of the wheel.
        engines: Engines that the wheel must contain.
        crates: The crates in the Rust engine.
    """
    licences = {"blood": BLOOD_LICENCES, "rust": notices.notice_files(crates)}
    files = {"__init__.py", "_adapters.py", "_loader.py", *(f"{e}/__init__.py" for e in ENGINES)}
    for engine in engines:
        system = tag.split("_")[0]
        files |= {f"{engine}/{name.format(engine)}" for name in LIBRARIES[system]}
        files |= {f"{engine}/licenses/{name}" for name in licences[engine] | MORE_LICENCES[system]}
    return {PACKAGE + name for name in files}


def needed_glibc(library: bytes) -> tuple[int, ...]:
    """Return the newest version of glibc that a Linux library asks for."""
    versions = re.findall(rb"GLIBC_(\d+(?:\.\d+)+)\0", library)
    return max((tuple(map(int, version.split(b"."))) for version in versions), default=())


def processor(library: bytes) -> int:
    """Return the number of the processor in the header of a library, or 0 for another file."""
    if library.startswith(b"\x7fELF"):
        return int.from_bytes(library[18:20], "little")
    if library.startswith(b"\xcf\xfa\xed\xfe"):  # Mach-O
        return int.from_bytes(library[4:8], "little")
    if library.startswith(b"MZ"):  # PE, whose header starts at the number in byte 60
        start = int.from_bytes(library[60:64], "little")
        return int.from_bytes(library[start + 4 : start + 6], "little")
    return 0


def check_crates(names: list[str], crates: list[notices.Crate]) -> None:
    """Raise an error if the wheel lacks a licence of a crate in the Rust engine.

    Args:
        names: Every file of the engines in the wheel.
        crates: The crates in the Rust engine.

    Raises:
        ValueError: If a licence file is missing. The error names the crate and its version.
    """
    for crate in crates:
        folder = f"{PACKAGE}rust/licenses/{crate.place}/"
        if missing := [file for file in crate.files if folder + file not in names]:
            raise ValueError(
                f"the wheel lacks licences of the crate {crate.name} {crate.version}: "
                f"{', '.join(missing)}. Run engines/rust/build.py and build the wheel again"
            )


def check(path: Path, tag: str, engines: list[str], crates: list[notices.Crate]) -> None:
    """Raise an error unless a wheel has exactly these engines.

    Args:
        path: The wheel.
        tag: Platform tag that the wheel must have.
        engines: Engines that the wheel must contain.
        crates: The crates in the Rust engine.

    Raises:
        ValueError: If a file is missing, empty or unexpected, or if a library needs a newer
            system than the tag or another processor.
    """
    if not re.fullmatch(rf"jaxgsa-[^-]+-py3-none-{re.escape(tag)}\.whl", path.name):
        raise ValueError(f"{path.name} does not have the tag {tag}")
    with zipfile.ZipFile(path) as wheel:
        entries = [entry for entry in wheel.infolist() if entry.filename.startswith(PACKAGE)]
        (metadata,) = (n for n in wheel.namelist() if n.endswith(".dist-info/WHEEL"))
        settings = wheel.read(metadata).decode().splitlines()
        names = [entry.filename for entry in entries]
        libraries = {n: wheel.read(n) for n in names if n.endswith((".so", ".dylib", ".dll"))}
    for line in (f"Tag: py3-none-{tag}", f"Root-Is-Purelib: {str(not engines).lower()}"):
        if line not in settings:
            raise ValueError(f"no line {line!r} in {settings}")

    check_crates(names, crates)
    wanted = expected_files(tag, engines, crates)
    if sorted(names) != sorted(wanted):
        missing, more = sorted(wanted - set(names)), sorted(set(names) - wanted)
        raise ValueError(f"missing: {missing}, unexpected: {more}, or a file is there twice")
    if empty := [entry.filename for entry in entries if not entry.file_size]:
        raise ValueError(f"empty: {empty}")
    for name, library in libraries.items():
        if processor(library) != next(n for m, n in PROCESSORS.items() if tag.endswith(f"_{m}")):
            raise ValueError(f"{name} is not for the processor of {tag}")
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
    _, dist, platform_tag, *wanted_engines = sys.argv
    linked = linked_crates(platform_tag) if "rust" in wanted_engines else []
    (built,) = Path(dist).glob("*.whl")
    check(built, platform_tag, wanted_engines, linked)
