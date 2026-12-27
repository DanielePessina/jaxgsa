"""Check the files of the compiled engine in a jaxgsa wheel, and print their sizes.

Usage: ``python engines/rust/check_wheel.py FOLDER TAG``. ``FOLDER`` holds one wheel and ``TAG`` is
its platform tag, for example ``macosx_11_0_arm64``. The pure wheel has the tag ``any`` and must
have no engine. Needs the standard library only, and Rust for a wheel with the engine:
``Cargo.lock`` decides which licences that wheel must have.
"""

import re
import struct
import sys
import zipfile
from pathlib import Path

import notices

PACKAGE = "jaxgsa/_engines/"
# The libraries by the first part of the tag.
LIBRARIES = {
    "macosx": {"libjaxgsa_rust.dylib"},
    "manylinux": {"libjaxgsa_rust.so", "libscipy_openblas.so"},
    "win": {"jaxgsa_rust.dll", "scipy_openblas.dll"},
}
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
    """Return the crates in the engine for a platform tag, or none for the pure wheel.

    Args:
        tag: Platform tag of a wheel.
    """
    return [] if tag == "any" else notices.linked_crates(rust_target(tag))


def expected_files(tag: str, crates: list[notices.Crate]) -> set[str]:
    """Return every file that the wheel must have below ``jaxgsa/_engines``.

    Args:
        tag: Platform tag of the wheel.
        crates: The crates in the engine.
    """
    files = {"__init__.py", "_adapters.py", "_loader.py", "rust/__init__.py"}
    if tag != "any":
        system = tag.split("_")[0]
        licences = notices.notice_files(crates) | MORE_LICENCES[system]
        files |= {f"rust/{name}" for name in LIBRARIES[system]}
        files |= {f"rust/licenses/{name}" for name in licences}
    return {PACKAGE + name for name in files}


def needed_glibc(library: bytes) -> tuple[int, ...]:
    """Return the newest version of glibc that a Linux library asks for."""
    versions = re.findall(rb"GLIBC_(\d+(?:\.\d+)+)\0", library)
    return max((tuple(map(int, version.split(b"."))) for version in versions), default=())


def needed_macos(library: bytes) -> tuple[int, int]:
    """Return the oldest macOS that a Mach-O library says it runs on."""
    at = 32  # the commands of the file start after its header
    for _ in range(int.from_bytes(library[16:20], "little")):
        command, size = struct.unpack_from("<II", library, at)
        if command == 0x32:  # LC_BUILD_VERSION: command, size, platform, oldest system
            version = int.from_bytes(library[at + 12 : at + 16], "little")
            return version >> 16, version >> 8 & 0xFF
        at += size
    raise ValueError("the library does not say which macOS it needs")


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


def check(path: Path, tag: str, crates: list[notices.Crate]) -> None:
    """Raise an error unless a wheel has exactly the files of the engine for its tag.

    Args:
        path: The wheel.
        tag: Platform tag that the wheel must have.
        crates: The crates in the engine.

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
    for line in (f"Tag: py3-none-{tag}", f"Root-Is-Purelib: {str(tag == 'any').lower()}"):
        if line not in settings:
            raise ValueError(f"no line {line!r} in {settings}")

    check_crates(names, crates)
    wanted = expected_files(tag, crates)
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
    if macos := re.match(r"macosx_(\d+)_(\d+)_", tag):
        for name, library in libraries.items():
            if (needed := needed_macos(library)) > tuple(map(int, macos.groups())):
                raise ValueError(f"{name} needs macOS {needed}, which is newer than {tag}")

    print(f"{path.name}: {path.stat().st_size:,} bytes")
    print(f"{'bytes':>12} {'in the wheel':>12}")
    for entry in entries:
        print(f"{entry.file_size:12,} {entry.compress_size:12,} {entry.filename}")
    full, packed = sum(e.file_size for e in entries), sum(e.compress_size for e in entries)
    print(f"{full:12,} {packed:12,} all")


if __name__ == "__main__":
    _, dist, platform_tag = sys.argv
    (built,) = Path(dist).glob("*.whl")
    check(built, platform_tag, linked_crates(platform_tag))
