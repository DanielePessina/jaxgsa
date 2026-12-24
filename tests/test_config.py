"""Tests for jaxgsa runtime configuration helpers."""

import math
import os
import warnings

import jax
import jax.numpy as jnp
import pytest
from jax.experimental.compilation_cache import compilation_cache

import jaxgsa
from jaxgsa._core import batching as _batching
from jaxgsa._core.warning_types import JaxgsaWarning

# JAX config is process-global; enable_compilation_cache mutates it. Snapshot the
# three flags this module touches and restore them after each test so the cache
# is not left enabled at a deleted tmp_path (which would leak into other tests).
_CACHE_FLAGS = (
    "jax_compilation_cache_dir",
    "jax_persistent_cache_min_compile_time_secs",
    "jax_persistent_cache_min_entry_size_bytes",
)


@pytest.fixture(autouse=True)
def _restore_jax_cache_config():
    saved = {flag: getattr(jax.config, flag) for flag in _CACHE_FLAGS}
    yield
    for flag, value in saved.items():
        jax.config.update(flag, value)
    compilation_cache.reset_cache()


def test_enable_compilation_cache_sets_config_and_expands_user(tmp_path, monkeypatch):
    """enable_compilation_cache wires up the JAX persistent-cache config flags.

    ``jax.config.update`` raises on an unknown flag name, so a successful call
    also confirms the three flag names are valid; the value read-backs confirm
    each was applied. A leading ``~`` in the path is expanded to the home
    directory.
    """
    returned = jaxgsa.config.enable_compilation_cache(
        tmp_path, min_compile_time_secs=2.5, min_entry_size_bytes=128
    )
    assert returned == str(tmp_path)
    # These flags are registered dynamically on jax.config, so read them back
    # with getattr: attribute access is the documented reader (jax.config.read
    # rejects contextmanager-backed flags), and getattr keeps it type-checkable.
    assert getattr(jax.config, "jax_compilation_cache_dir") == str(tmp_path)
    assert getattr(jax.config, "jax_persistent_cache_min_compile_time_secs") == 2.5
    assert getattr(jax.config, "jax_persistent_cache_min_entry_size_bytes") == 128

    monkeypatch.setenv("HOME", str(tmp_path))
    returned = jaxgsa.config.enable_compilation_cache("~/jaxgsa-cache")
    assert returned == str(tmp_path / "jaxgsa-cache")
    # The default stores every program: most compile in less than 1 s.
    assert getattr(jax.config, "jax_persistent_cache_min_compile_time_secs") == 0.0


def _compile_something(factor: float) -> None:
    """Compile and run a new small program."""
    jax.jit(lambda x: x * factor + 1.0)(jnp.ones(3)).block_until_ready()


def test_the_cache_moves_to_the_new_directory(tmp_path):
    """Kernels go to the requested directory, also if JAX has another cache open."""
    first, second = tmp_path / "first", tmp_path / "second"
    jaxgsa.config.enable_compilation_cache(first)
    _compile_something(2.5)
    n_first = len(list(first.iterdir()))
    assert n_first > 0
    jaxgsa.config.enable_compilation_cache(second)
    _compile_something(3.5)
    assert len(list(second.iterdir())) > 0
    assert len(list(first.iterdir())) == n_first


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file permissions")
def test_a_read_only_cache_is_read_and_warns_once(tmp_path):
    jaxgsa.config.enable_compilation_cache(tmp_path)
    _compile_something(4.5)
    entries = sorted(tmp_path.iterdir())
    tmp_path.chmod(0o555)
    try:
        with pytest.warns(JaxgsaWarning, match="cannot write") as caught:
            jaxgsa.config.enable_compilation_cache(tmp_path)
        assert len(caught) == 1
        hits = []
        jax.monitoring.register_event_listener(lambda name, **_: hits.append(name))
        jax.clear_caches()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _compile_something(4.5)  # in the cache
            _compile_something(5.5)  # not in the cache
        assert "/jax/compilation_cache/cache_hits" in hits
        assert sorted(tmp_path.iterdir()) == entries
    finally:
        jax.monitoring.clear_event_listeners()
        tmp_path.chmod(0o755)


@pytest.fixture
def _restore_memory_budget():
    """Restore the process-global memory budget after a test mutates it."""
    saved = _batching._memory_budget_bytes
    yield
    # Assign the module global directly: ``None`` (never set) must be
    # restorable as ``None``, which the int-typed internal setter cannot do.
    _batching._memory_budget_bytes = saved


def test_default_budget_is_2_gib_and_2048_restates_it(_restore_memory_budget):
    """T4: the default is 2 GiB, and a bare 2048 (megabytes) restates it.

    2147483648 is written out rather than as ``2 * 1024**3`` so that the
    assertion cannot follow the source if the multiplier ever changes.
    """
    assert jaxgsa.config.get_memory_budget() == 2048.0
    assert jaxgsa.config.get_memory_budget(unit="b") == 2147483648
    jaxgsa.config.set_memory_budget(2048)
    assert jaxgsa.config.get_memory_budget(unit="b") == 2147483648


def test_each_unit_resolves_to_its_exact_byte_count(_restore_memory_budget):
    """T4: every accepted unit is binary, and its byte value is exact.

    Oracle: the definition itself. ``kb``/``mb``/``gb``/``tb`` are powers of
    1024, and the ``*ib`` spellings are exact synonyms. Unit names are
    harmonised by stripping and lowercasing, and an unknown unit names the
    input it rejected.
    """
    for unit, factor in (("b", 1), ("kb", 1024), ("kib", 1024)):
        jaxgsa.config.set_memory_budget(3, unit=unit)
        assert jaxgsa.config.get_memory_budget(unit="b") == 3 * factor
    jaxgsa.config.set_memory_budget(7, unit="\tMiB\n")
    assert jaxgsa.config.get_memory_budget() == 7.0

    with pytest.raises(ValueError, match="unknown memory unit") as exc:
        jaxgsa.config.set_memory_budget(1, unit="megabytes")
    assert repr("megabytes") in str(exc.value)
    with pytest.raises(ValueError, match="unknown memory unit"):
        jaxgsa.config.get_memory_budget(unit="megabytes")


def test_values_convert_to_bytes(_restore_memory_budget):
    """T4: a bare number is megabytes, a float is legal, a fractional byte rounds."""
    jaxgsa.config.set_memory_budget(256)
    assert jaxgsa.config.get_memory_budget() == 256.0

    jaxgsa.config.set_memory_budget(1.5, unit="gb")
    assert jaxgsa.config.get_memory_budget() == 1536.0

    jaxgsa.config.set_memory_budget(1.6, unit="b")
    budget = jaxgsa.config.get_memory_budget(unit="b")
    assert budget == 2
    assert isinstance(budget, int)


def test_invalid_values_are_rejected():
    """T4: bool is an int subclass in Python, and must not slip through."""
    for bad in (True, False, 0, -0.5, math.inf, -math.inf, math.nan, "512MiB", None, [512]):
        with pytest.raises(ValueError, match="positive, finite number"):
            jaxgsa.config.set_memory_budget(bad)
    # A value that rounds away to zero bytes is not a usable budget either.
    with pytest.raises(ValueError, match="at least 1 byte"):
        jaxgsa.config.set_memory_budget(0.4, unit="b")


def test_large_unitless_value_is_megabytes(_restore_memory_budget):
    """T4: there is no bytes-shaped guard. A bare number is always megabytes."""
    jaxgsa.config.set_memory_budget(512 * 1024**2)
    assert jaxgsa.config.get_memory_budget() == 512 * 1024**2


def test_get_memory_budget_defaults_to_megabytes_like_the_setter(_restore_memory_budget):
    """T4: the no-argument return value is MB, and bytes are an int on request."""
    jaxgsa.config.set_memory_budget(256)
    assert jaxgsa.config.get_memory_budget() == 256.0
    budget = jaxgsa.config.get_memory_budget(unit="b")
    assert budget == 268435456
    assert isinstance(budget, int)
    jaxgsa.config.set_memory_budget(jaxgsa.config.get_memory_budget())
    assert jaxgsa.config.get_memory_budget(unit="b") == 268435456
    jaxgsa.config.set_memory_budget(1536, unit="mb")
    assert jaxgsa.config.get_memory_budget(unit="mb") == 1536.0
    assert jaxgsa.config.get_memory_budget(unit="gb") == 1.5


def test_set_memory_budget_warns_when_bytes_read_as_mb():
    """Bytes passed with the default unit land above 1 TiB and must warn."""
    from jaxgsa import JaxgsaWarning

    old = _batching.get_memory_budget()
    try:
        with pytest.warns(JaxgsaWarning, match=r"read in 'mb'|read in mb|unit=\"b\""):
            jaxgsa.config.set_memory_budget(2 * 2**30)
        with pytest.warns(JaxgsaWarning, match="gib"):
            jaxgsa.config.set_memory_budget(2 * 2**30)
    finally:
        _batching._set_memory_budget(old)


def test_set_memory_budget_sane_values_do_not_warn(recwarn):
    """Ordinary budgets, in any unit, stay silent."""
    old = _batching.get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(512)
        jaxgsa.config.set_memory_budget(2 * 2**30, unit="b")
        jaxgsa.config.set_memory_budget(2, unit="gib")
    finally:
        _batching._set_memory_budget(old)
    assert not [w for w in recwarn if "set_memory_budget" in str(w.message)]
