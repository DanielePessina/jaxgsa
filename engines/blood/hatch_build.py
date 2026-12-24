"""Put the compiled engine in a wheel of jaxgsa, if ``build.py`` asks for it."""

import os
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

ENGINE = "jaxgsa/_engines/blood"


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
        root = Path(self.root)
        libraries = [p for p in (root / "src" / ENGINE).iterdir() if p.suffix in {".so", ".dylib"}]
        licences = [*(root / "engines/blood/licenses").iterdir()]
        assert libraries and licences
        for path in libraries:
            build_data["force_include"][str(path)] = f"{ENGINE}/{path.name}"
        for path in licences:
            build_data["force_include"][str(path)] = f"{ENGINE}/licenses/{path.name}"
