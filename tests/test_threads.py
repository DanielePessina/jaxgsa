"""``map_blocks`` gives what one plain call gives, whatever the blocks are."""

from __future__ import annotations

import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa._core import batching, threads

pytestmark = pytest.mark.skipif(jax.default_backend() != "cpu", reason="CPU only")


@pytest.fixture(autouse=True)
def four_cpus(monkeypatch):
    """Use threads also on a machine with one core."""
    monkeypatch.setattr(threads, "usable_cpus", lambda: 4)


def _rows(n):
    return {"a": jnp.arange(n, dtype=jnp.float32), "b": jnp.ones((n, 2), jnp.int32)}


def _fn(offset, rows):
    return rows["a"] ** 2 + offset, rows["b"] * rows["a"][:, None]


@pytest.mark.parametrize("n", [1, 4, 8, 9, 50, 101])
@pytest.mark.parametrize("size", [None, 1, 7])
def test_blocks_match_one_plain_call(n, size):
    """T4: also when the last block is not full, and in the order of the items."""
    offset = jnp.asarray(3.0, jnp.float32)
    got = threads.map_blocks(_fn, (offset,), _rows(n), bytes_per_task=1, size=size)
    for a, b in zip(got, _fn(offset, _rows(n)), strict=True):
        assert isinstance(a, jax.Array) and a.dtype == b.dtype
        np.testing.assert_allclose(a, b, rtol=1e-6)


def _threads_used(n, **kwargs):
    """Return the threads that ran ``n`` items."""
    used = set()

    def fn(rows):
        used.add(threading.get_ident())
        return rows["a"]

    threads.map_blocks(fn, (), _rows(n), **kwargs)
    return used


def test_plain_call_for_few_items_or_little_memory():
    here = {threading.get_ident()}
    assert _threads_used(5, bytes_per_task=1) == here
    assert _threads_used(50, bytes_per_task=batching.get_memory_budget()) == here
    assert here.isdisjoint(_threads_used(50, bytes_per_task=1))


def test_transforms_see_one_plain_call():
    """T4: a traced operand or a traced item must not reach a pool thread."""

    def total(offset):
        return threads.map_blocks(_fn, (offset,), _rows(50), bytes_per_task=1)[0].sum()

    offset = jnp.asarray(2.0, jnp.float32)
    np.testing.assert_allclose(jax.jit(total)(offset), total(offset), rtol=1e-6)
    np.testing.assert_allclose(jax.grad(total)(offset), 50.0)
    np.testing.assert_allclose(jax.jacfwd(total)(offset), 50.0)


@pytest.mark.parametrize("on", [False, True])
def test_blocks_run_under_the_callers_config(on):
    """A context manager sets the flag on one thread only."""
    seen = []

    def fn(rows):
        seen.append(bool(jax.config.jax_enable_x64))
        return rows["a"].astype(jnp.float64 if on else jnp.float32) / 3

    with jax.enable_x64(on):
        out = threads.map_blocks(fn, (), _rows(50), bytes_per_task=1)
    assert len(seen) > 1 and set(seen) == {on}
    assert out.dtype == (jnp.float64 if on else jnp.float32)


def test_an_error_in_a_block_reaches_the_caller():
    def fn(rows):
        raise ValueError("bad block")

    with pytest.raises(ValueError, match="bad block"):
        threads.map_blocks(fn, (), _rows(50), bytes_per_task=1)
