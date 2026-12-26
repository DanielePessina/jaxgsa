"""Put the compiled engine in a wheel of jaxgsa, if ``JAXGSA_ENGINE_TAG`` asks for it."""

import os
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

PACKAGE = "jaxgsa/_engines/rust"
# The suffix of a library, by the first part of the platform tag.
SUFFIXES = {"macosx": ".dylib", "manylinux": ".so", "win": ".dll"}


def engine_files(root: Path, tag: str) -> dict[str, str]:
    """Return the files of the engine that is built for a platform.

    Args:
        root: Folder of the repository.
        tag: Platform tag of the wheel, such as ``macosx_11_0_arm64``.

    Returns:
        The place in the wheel of each library and licence, by its path.

    Raises:
        ValueError: If the engine is not built, or if it has no licences.
    """
    folder = root / "src" / PACKAGE
    libraries = list(folder.glob(f"*{SUFFIXES[tag.split('_')[0]]}"))
    # The folder can also hold a copy of OpenBLAS, which is no engine by itself.
    if not any("jaxgsa_rust" in path.name for path in libraries):
        raise ValueError(f"no compiled engine for {tag} in src/{PACKAGE}")
    # The build script of the engine puts them there.
    licences = [path for path in (folder / "licenses").rglob("*") if path.is_file()]
    if not licences:
        raise ValueError(f"the compiled engine has no licences in src/{PACKAGE}/licenses")
    return {
        str(path): f"{PACKAGE}/{path.relative_to(folder).as_posix()}"
        for path in libraries + licences
    }


class CompiledEngine(BuildHookInterface):
    """Add the library, its licences and the platform tag to a wheel.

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
