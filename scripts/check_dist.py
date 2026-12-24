"""Check the files of a release before their upload to PyPI, or before a dry run ends.

Usage: ``python scripts/check_dist.py dist``. PyPI never lets a file be replaced, so a wrong file
costs a version number. Needs the standard library only.
"""

import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

ENGINE = "jaxgsa/_engines/blood/"
MACOS = {"libjaxgsa_blood.dylib"}
LINUX = {"libjaxgsa_blood.so", "libscipy_openblas.so"}
BLOOD_LICENCES = {"Blood-LICENSE", "Blood-THIRD-PARTY-NOTICES.md", "Blood-UNICODE-LICENSE.txt"}
LINUX_LICENCES = BLOOD_LICENCES | {"OpenBLAS-LICENSE.txt", "Zig-LICENSE.txt"}
# What each wheel has more than the pure one: libraries and licences.
WHEELS: dict[str, tuple[set[str], set[str]]] = {
    "any": (set(), set()),
    "macosx_11_0_arm64": (MACOS, BLOOD_LICENCES),
    "manylinux_2_27_x86_64": (LINUX, LINUX_LICENCES),
    "manylinux_2_27_aarch64": (LINUX, LINUX_LICENCES),
}


def check(folder: Path, version: str) -> None:
    """Raise an error unless ``folder`` holds exactly the files of a release.

    Args:
        folder: Folder with the built files.
        version: Version that every file must have.

    Raises:
        ValueError: If a file is missing, unexpected or has the wrong contents.
    """
    names = {tag: f"jaxgsa-{version}-py3-none-{tag}.whl" for tag in WHEELS}
    sdist = f"jaxgsa-{version}.tar.gz"
    found = {p.name for p in folder.iterdir() if p.name != ".gitignore"}
    if found != (wanted := {*names.values(), sdist}):
        raise ValueError(
            f"missing: {sorted(wanted - found)}, unexpected: {sorted(found - wanted)}"
        )

    common: dict[str, bytes] = {}
    for tag, (libraries, licences) in WHEELS.items():
        with zipfile.ZipFile(folder / names[tag]) as wheel:
            files = {name: wheel.read(name) for name in wheel.namelist()}
        info = f"jaxgsa-{version}.dist-info/"
        settings = files.pop(f"{info}WHEEL").decode().splitlines()
        files.pop(f"{info}RECORD")
        for line in (f"Tag: py3-none-{tag}", f"Root-Is-Purelib: {str(tag == 'any').lower()}"):
            if line not in settings:
                raise ValueError(f"{names[tag]}: no line {line!r} in {settings}")
        for name in [*libraries, *(f"licenses/{licence}" for licence in licences)]:
            if not files.pop(ENGINE + name, b""):
                raise ValueError(f"{names[tag]}: {name} is missing or empty")
        # The rest, which includes every Python file and the metadata, is the same in all wheels.
        common = common or files
        if files != common:
            different = {n for n in files.keys() | common.keys() if files.get(n) != common.get(n)}
            raise ValueError(f"{names[tag]}: differs from the pure wheel in {sorted(different)}")

    with tarfile.open(folder / sdist) as archive:
        members = archive.getnames()
    for name in [*common, *members]:
        if name.endswith((".so", ".dylib", ".dll", ".pyd")):
            raise ValueError(f"{name} does not belong in the pure wheel or the sdist")
    print(f"{len(found)} files are complete:", *sorted(found), sep="\n  ")


if __name__ == "__main__":
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    check(Path(sys.argv[1]), project["version"])
