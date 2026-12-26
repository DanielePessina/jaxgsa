"""The licences of everything that the compiler puts into the Rust engine.

`build.py` and `web/build.py` copy them next to what they build, and `check_wheel.py` looks for
them in a wheel. The crates come from `Cargo.lock` through `cargo metadata`, and the texts of the
standard library from the Rust toolchain, so there is no list to maintain. Needs Rust, and no
Python package.
"""

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ENGINE_LICENCE = "Rust-engine-LICENSE.txt"
NOTICE = "Rust-NOTICE.txt"
CRATES = "crates"
# The texts below share/doc/rust of the toolchain, by the name that they get here. The last one
# holds the notices of all code in the standard library, that of others included.
STD_TEXTS = {
    "Rust-std-MIT.txt": "licenses/MIT.txt",
    "Rust-std-Apache-2.0.txt": "licenses/Apache-2.0.txt",
    "Rust-std-COPYRIGHT-library.html": "COPYRIGHT-library.html",
}
# The usual names of licence files, such as LICENSE-MIT, LICENSE_MIT, MIT-LICENSE, COPYING and
# NOTICE.txt. A prefix or suffix separated by punctuation is allowed.
LICENCE_NAME = re.compile(
    r"(?:[^/]*[-_.])?(?:licen[cs]es?|unlicen[cs]e|copying|copyright|notices?)(?:[-_.][^/]*)?",
    re.I,
)


@dataclass(frozen=True)
class Crate:
    """A crate in the engine.

    Attributes:
        name: Name of the crate.
        version: Version of the crate.
        licence: Its licence as in its manifest, such as ``MIT OR Apache-2.0``.
        folder: Folder with its source.
        files: Its licence files, relative to ``folder``, with ``/`` between the parts.
    """

    name: str
    version: str
    licence: str
    folder: Path
    files: tuple[str, ...]

    @property
    def place(self) -> str:
        """The folder of its licence files, below the folder of all licences."""
        return f"{CRATES}/{self.name}-{self.version}"


def run(tool: str, *arguments: str) -> str:
    """Run a Rust tool in the folder of the engine and return what it prints.

    Args:
        tool: ``cargo`` or ``rustc``.
        *arguments: Its arguments.

    Raises:
        FileNotFoundError: If Rust is not installed.
    """
    path = f"{Path.home() / '.cargo/bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    program = shutil.which(tool, path=path)
    if program is None:
        raise FileNotFoundError(f"{tool} is missing; install Rust with rustup")
    environment = os.environ | {"PATH": path}
    done = subprocess.run(
        [program, *arguments],
        check=True,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        cwd=HERE,
        env=environment,
    )
    return done.stdout.strip()


def host_target() -> str:
    """Return the target that Rust builds for when no other is given."""
    (line,) = (v for v in run("rustc", "-vV").splitlines() if v.startswith("host: "))
    return line.removeprefix("host: ")


def licence_files(folder: Path, named: str | None = None) -> tuple[str, ...]:
    """Return the licence files at the top of a crate, and those in a folder ``LICENSES``.

    Args:
        folder: Folder with the source of the crate.
        named: The licence file that its manifest names, if any.
    """
    base = folder.resolve()
    found: set[Path] = set()
    if named:
        candidate = (base / named).resolve()
        if candidate.is_file() and candidate.is_relative_to(base):
            found.add(candidate)
    for path in base.iterdir():
        if LICENCE_NAME.fullmatch(path.name):
            found |= {path} if path.is_file() else {p for p in path.rglob("*") if p.is_file()}
    return tuple(sorted(path.relative_to(base).as_posix() for path in found))


def crates_of(metadata: dict[str, Any]) -> list[Crate]:
    """Return every crate that the engine links, without the engine itself.

    Args:
        metadata: The output of ``cargo metadata`` for one target.

    Returns:
        The crates in the order of their names. Those that only a build script or a test uses are
        not in the engine, so they are left out.

    Raises:
        ValueError: If a crate has no licence file.
    """
    needs = {node["id"]: node["deps"] for node in metadata["resolve"]["nodes"]}
    root = metadata["resolve"]["root"]
    linked, to_visit = {root}, [root]
    while to_visit:
        for need in needs[to_visit.pop()]:
            # A kind of None is an ordinary dependency. The others are "build" and "dev".
            if need["pkg"] not in linked and any(k["kind"] is None for k in need["dep_kinds"]):
                linked.add(need["pkg"])
                to_visit.append(need["pkg"])
    crates = []
    for package in metadata["packages"]:
        if package["id"] not in linked - {root}:
            continue
        folder = Path(package["manifest_path"]).parent
        files = licence_files(folder, package["license_file"])
        if not files:
            raise ValueError(
                f"the crate {package['name']} {package['version']} has no licence file in {folder}"
            )
        licence = package["license"] or "see its files"
        crates.append(Crate(package["name"], package["version"], licence, folder, files))
    return sorted(crates, key=lambda crate: crate.place)


def linked_crates(target: str) -> list[Crate]:
    """Return every crate of ``Cargo.lock`` that the engine links for a target.

    Args:
        target: Target of Rust, such as ``x86_64-unknown-linux-gnu``.
    """
    options = ("--locked", "--format-version", "1", "--filter-platform", target)
    return crates_of(json.loads(run("cargo", "metadata", *options)))


def notice_files(crates: list[Crate]) -> set[str]:
    """Return every file that :func:`write_notices` writes, relative to its folder.

    Args:
        crates: The crates in the engine.
    """
    own = {f"{crate.place}/{file}" for crate in crates for file in crate.files}
    return {ENGINE_LICENCE, NOTICE, *STD_TEXTS} | own


def notice_text(rust: str, crates: list[Crate]) -> str:
    """Return the text that says which licence file belongs to what.

    Args:
        rust: Version of Rust, as ``rustc --version`` prints it.
        crates: The crates in the engine.
    """
    lines = [
        "The Rust engine of jaxgsa holds compiled code of the projects below.",
        "",
        f"jaxgsa, BSD-3-Clause: {ENGINE_LICENCE}",
        "",
        f"The Rust standard library, from {rust}",
        "https://github.com/rust-lang/rust, copyright The Rust Project Developers",
        "MIT OR Apache-2.0. The last file also has the notices of the code of others in it.",
        *(f"  {name}" for name in STD_TEXTS),
    ]
    for crate in crates:
        lines += ["", f"{crate.name} {crate.version}, from Cargo.lock", crate.licence]
        lines += [f"  {crate.place}/{file}" for file in crate.files]
    return "\n".join(lines) + "\n"


def write_notices(folder: Path, target: str) -> list[Crate]:
    """Write the licences of everything that the engine links for a target.

    Licences from an earlier build go away first. Other files in ``folder`` stay.

    Args:
        folder: Folder for the licences. It is made if it does not exist.
        target: Target of Rust that the engine was built for.

    Returns:
        The crates in the engine.

    Raises:
        FileNotFoundError: If the Rust toolchain lacks a text.
    """
    crates = linked_crates(target)
    texts = Path(run("rustc", "--print", "sysroot")) / "share/doc/rust"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(folder / CRATES, ignore_errors=True)
    for old in folder.glob("Rust-*"):
        old.unlink()
    shutil.copyfile(HERE.parents[1] / "LICENSE", folder / ENGINE_LICENCE)
    for name, source in STD_TEXTS.items():
        if not (texts / source).is_file():
            raise FileNotFoundError(f"the Rust toolchain has no {texts / source}")
        shutil.copyfile(texts / source, folder / name)
    for crate in crates:
        for file in crate.files:
            place = folder / crate.place / file
            place.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(crate.folder / file, place)
    text = notice_text(run("rustc", "--version"), crates)
    (folder / NOTICE).write_text(text, encoding="utf-8", newline="\n")
    return crates
