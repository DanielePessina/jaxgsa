"""The package version must tell which interface to jaxgsa it has."""

import tomllib
from pathlib import Path

from jaxgsa._core.engines import INTERFACE

import jaxgsa_blood


def test_the_version_contains_the_interface():
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    version = tomllib.loads(text)["project"]["version"]
    assert version.split(".")[:2] == ["0", str(jaxgsa_blood.JAXGSA_INTERFACE)]
    assert jaxgsa_blood.JAXGSA_INTERFACE == INTERFACE
