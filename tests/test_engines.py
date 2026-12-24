"""How jaxgsa finds a compiled engine, with stand-ins for the installed package."""

import platform
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from jaxgsa._core import engines


def _install(monkeypatch: pytest.MonkeyPatch, load: Any, here: tuple[str, str]) -> None:
    """Pretend that this is the platform ``here`` with one engine, or none if ``load`` is None."""
    points = [] if load is None else [SimpleNamespace(load=load)]
    monkeypatch.setattr(engines, "entry_points", lambda *, group, name: points)
    monkeypatch.setattr(sys, "platform", here[0])
    monkeypatch.setattr(platform, "machine", lambda: here[1])


def _broken() -> None:
    raise OSError("wrong architecture")


LINUX = ("linux", "x86_64")


@pytest.mark.parametrize(
    ("load", "here", "message"),
    [
        (None, LINUX, r"^jaxgsa\.rank\.analyze: .*needs jaxgsa-blood, which is not on PyPI yet"),
        (None, ("win32", "AMD64"), r"no version for win32 AMD64\. Use engine='jax'"),
        (None, ("darwin", "x86_64"), r"no version for darwin x86_64"),
        (_broken, LINUX, r"jaxgsa-blood does not load: wrong architecture"),
        (lambda: SimpleNamespace().symbol, LINUX, r"jaxgsa-blood does not load: .*symbol"),
        (lambda: SimpleNamespace(), LINUX, r"interface version None"),
        (lambda: SimpleNamespace(JAXGSA_INTERFACE=99), LINUX, r"version 99.*Update jaxgsa and"),
    ],
)
def test_an_engine_that_cannot_run_says_why(monkeypatch, load, here, message):
    _install(monkeypatch, load, here)
    with pytest.raises(ImportError, match=message):
        engines.load_engine("blood", "jaxgsa.rank.analyze")


def test_a_matching_engine_loads(monkeypatch):
    module = SimpleNamespace(JAXGSA_INTERFACE=engines.INTERFACE)
    _install(monkeypatch, lambda: module, LINUX)
    assert engines.load_engine("blood", "jaxgsa.rank.analyze") is module
