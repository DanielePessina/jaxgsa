"""The single-precision substitutions of ``engines/blood/build.py``."""

import importlib.util
from pathlib import Path

import pytest


def _build_script():
    path = Path(__file__).resolve().parents[1] / "engines" / "blood" / "build.py"
    spec = importlib.util.spec_from_file_location("jaxgsa_blood_build", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_float32_substitution_matches_a_kernel(tmp_path):
    _build_script().stage_sources(tmp_path, linux=False)


def test_an_unmatched_float32_substitution_stops_the_build(tmp_path, monkeypatch):
    build = _build_script()
    monkeypatch.setattr(build, "SINGLE_RULES", [*build.SINGLE_RULES, ("NOT_IN_ANY_KERNEL", "x")])
    with pytest.raises(SystemExit, match="NOT_IN_ANY_KERNEL"):
        build.stage_sources(tmp_path, linux=False)
