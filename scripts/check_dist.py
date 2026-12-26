"""Check the files of a release before their upload to PyPI, or before a dry run ends.

Usage: ``python scripts/check_dist.py dist``. PyPI never lets a file be replaced, so a wrong file
costs a version number. Needs the standard library, and Rust for the list of licences.
"""

import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines/rust"))
import check_wheel  # noqa: E402

# The platform tag of each wheel. The pure one is first.
TAGS = (
    "any",
    "macosx_15_0_arm64",
    "manylinux_2_27_x86_64",
    "manylinux_2_27_aarch64",
    "win_amd64",
)


def check(folder: Path, version: str) -> None:
    """Raise an error unless ``folder`` holds exactly the files of a release.

    Args:
        folder: Folder with the built files.
        version: Version that every file must have.

    Raises:
        ValueError: If a file is missing, unexpected or has the wrong contents.
    """
    names = {tag: f"jaxgsa-{version}-py3-none-{tag}.whl" for tag in TAGS}
    sdist = f"jaxgsa-{version}.tar.gz"
    found = {p.name for p in folder.iterdir() if p.name != ".gitignore"}
    if found != (wanted := {*names.values(), sdist}):
        raise ValueError(
            f"missing: {sorted(wanted - found)}, unexpected: {sorted(found - wanted)}"
        )

    common: dict[str, bytes] = {}
    pure = check_wheel.expected_files("any", [], [])
    for tag, name in names.items():
        engines = [] if tag == "any" else ["rust"]
        crates = check_wheel.linked_crates(tag) if engines else []
        check_wheel.check(folder / name, tag, engines, crates)
        # The rest, which includes every Python file and the metadata, is the same in all wheels.
        info = f"jaxgsa-{version}.dist-info/"
        own = check_wheel.expected_files(tag, engines, crates) - pure
        own |= {f"{info}WHEEL", f"{info}RECORD"}
        with zipfile.ZipFile(folder / name) as wheel:
            files = {n: wheel.read(n) for n in wheel.namelist() if n not in own}
        common = common or files
        if files != common:
            different = {n for n in files.keys() | common.keys() if files.get(n) != common.get(n)}
            raise ValueError(f"{name}: differs from the pure wheel in {sorted(different)}")

    with tarfile.open(folder / sdist) as archive:
        members = archive.getnames()
    for name in [*common, *members]:
        if name.endswith((".so", ".dylib", ".dll", ".pyd")):
            raise ValueError(f"{name} does not belong in the pure wheel or the sdist")
    print(f"{len(found)} files are complete:", *sorted(found), sep="\n  ")


if __name__ == "__main__":
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    check(Path(sys.argv[1]), project["version"])
