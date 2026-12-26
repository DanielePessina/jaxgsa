"""Put the compiled engines in a wheel of jaxgsa, if ``JAXGSA_ENGINE_TAG`` asks for it."""

import os
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

PACKAGE = "jaxgsa/_engines"
# Each engine and the folder that its build script fills with licences.
LICENCES = {"blood": "engines/blood/licenses", "rust": "src/jaxgsa/_engines/rust/licenses"}
# The suffix of a library, by the first part of the platform tag.
SUFFIXES = {"macosx": ".dylib", "manylinux": ".so", "win": ".dll"}


def engine_files(root: Path, tag: str) -> dict[str, str]:
    """Return the files of every engine that is built for a platform.

    Args:
        root: Folder of the repository.
        tag: Platform tag of the wheel, such as ``macosx_15_0_arm64``.

    Returns:
        The place in the wheel of each library and licence, by its path.

    Raises:
        ValueError: If no engine is built, or if one has no licences.
    """
    suffix = SUFFIXES[tag.split("_")[0]]
    files = {}
    for engine, folder in LICENCES.items():
        libraries = list((root / "src" / PACKAGE / engine).glob(f"*{suffix}"))
        # The folder can also hold a copy of OpenBLAS, which is no engine by itself.
        if not any(f"jaxgsa_{engine}" in path.name for path in libraries):
            continue
        licence_root = root / folder
        licences = [path for path in licence_root.rglob("*") if path.is_file()]
        if not licences:
            raise ValueError(f"the engine {engine!r} has no licences in {folder}")
        files |= {str(path): f"{PACKAGE}/{engine}/{path.name}" for path in libraries}
        files |= {
            str(path): f"{PACKAGE}/{engine}/licenses/{path.relative_to(licence_root).as_posix()}"
            for path in licences
        }
    if not files:
        raise ValueError(f"no compiled engine for {tag} in src/{PACKAGE}")
    return files


class CompiledEngine(BuildHookInterface):
    """Add the libraries, their licences and the platform tag to a wheel.

    Every other build, such as ``uv build`` or ``uv sync``, gives the pure
    Python package and needs no compiler.
    """

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Change the settings of the wheel.

        Args:
            version: Kind of wheel, unused.
            build_data: Settings of the wheel, changed in place.
        """
        tag = os.environ.get("JAXGSA_ENGINE_TAG")
        if not tag:
            return
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{tag}"
        build_data["force_include"].update(engine_files(Path(self.root), tag))
