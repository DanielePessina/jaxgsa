"""Give the wheel the tag of the library it carries: any Python 3, one platform."""

import os
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class PlatformTag(BuildHookInterface):
    """Read the platform tag that ``build.py`` sets."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Set the tag of the wheel.

        Args:
            version: Kind of wheel, unused.
            build_data: Settings of the wheel, changed in place.

        Raises:
            RuntimeError: If ``build.py`` did not start this build.
        """
        tag = os.environ.get("JAXGSA_BLOOD_TAG")
        if not tag:
            raise RuntimeError("Build jaxgsa-blood with `uv run --script build.py`; see README.md")
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{tag}"
