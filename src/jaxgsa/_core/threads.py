"""Run one compiled program many times, from several threads.

Nothing in this module is public API. See :mod:`jaxgsa._core`.

On the CPU, XLA runs a program of many small steps on one core. A program that
is called for many independent parts of one analysis can use the other cores if
the calls come from a thread pool. Each part runs the same program whichever
thread runs it, so the results do not depend on the number of threads.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from typing import Any, TypeVar

import jax
import numpy as np
from jax import Array

from jaxgsa._core import cpu
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.precision import is_traced, runs_on_cpu

_T = TypeVar("_T")
_A = TypeVar("_A")

# Fewest items of map_blocks in one block. Starting a program costs about 50 us.
_MIN_BLOCK = 4

# Blocks per thread, so that a slow core does not hold up the others.
BLOCKS_PER_WORKER = 3


def usable_cpus() -> int:
    """Return the number of CPUs this process may run on.

    Respects affinity and cgroup limits where the platform reports them,
    and falls back to the machine's CPU count.

    Returns:
        A CPU count of at least 1.
    """
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        return process_cpu_count() or 1
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        return len(sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def worker_count(bytes_per_task: int, n_tasks: int) -> int:
    """Return how many tasks may run at the same time.

    Args:
        bytes_per_task: Memory one running task holds.
        n_tasks: Number of tasks.

    Returns:
        A count in ``[1, n_tasks]``, from the CPUs and the memory budget.
    """
    by_memory = get_memory_budget() // max(bytes_per_task, 1)
    return int(max(1, min(n_tasks, usable_cpus(), by_memory)))


def _thread_local_config() -> list[tuple[Any, Any]] | None:
    """Capture the JAX config values set on the calling thread only.

    Context managers such as ``jax.enable_x64()`` or ``jax.default_device()``
    set a thread-local value, which a pool thread does not see. Each pair
    here is re-entered in the worker by :func:`_in_config`.

    Returns:
        ``(state, value)`` pairs for every config option with a thread-local
        value, or ``None`` if this JAX version does not expose them. The
        caller then runs everything on its own thread.
    """
    try:
        from jax._src import config as jax_config  # noqa: PLC0415

        unset = jax_config.config_ext.unset
        states = list(jax_config.config_states.values())
        return [(state, value) for state in states if (value := state.get_local()) is not unset]
    except AttributeError:
        return None


def _numpy_rules() -> Callable[[], None]:
    """Return a function that gives a new thread the caller's NumPy promotion rules.

    NumPy 2.1 starts each new thread with its old rules, where ``2.0 *
    np.float32(1)`` is a float64. A program traced there would turn float32 data
    into float64 results. Later versions have only the new rules.
    """
    get, put = (getattr(np, f"_{verb}_promotion_state", None) for verb in ("get", "set"))
    if get is None or put is None:
        return lambda: None
    return partial(put, get())


def _in_config(local: list[tuple[Any, Any]], fn: Callable[[], Any]) -> Any:
    """Run ``fn()`` with the captured thread-local config values entered."""
    from jax._src import config as jax_config  # noqa: PLC0415

    with contextlib.ExitStack() as stack:
        for state, value in local:
            stack.enter_context(jax_config.StateContextManager(state, value))
        return fn()


def run_tasks(fn: Callable[[_A], _T], tasks: Sequence[_A], workers: int) -> list[_T]:
    """Return ``[fn(task) for task in tasks]``, computed by several threads.

    Each task runs under the caller's thread-local JAX config and NumPy promotion
    rules. When the tasks
    share a program that is not compiled yet, JAX compiles it once and the
    other threads wait for it.

    Args:
        fn: The work of one task. Its arrays are ready when it returns.
        tasks: The tasks.
        workers: Threads, from :func:`worker_count`.

    Returns:
        One result per task, in order.
    """

    def ready(task: _A) -> _T:
        return jax.block_until_ready(fn(task))

    local = _thread_local_config() if workers > 1 else None
    if local is None or len(tasks) < 2:
        return [ready(task) for task in tasks]
    pool = ThreadPoolExecutor(max_workers=workers, initializer=_numpy_rules())
    futures: list[Future[_T]] = []
    try:
        for task in tasks:
            try:
                futures.append(pool.submit(_in_config, local, partial(ready, task)))
            except RuntimeError:
                # Python starts no thread after the end of the main script, but a
                # user's own thread can still be in an analysis. The calling thread
                # does the tasks that no pool thread took.
                pool.shutdown(wait=True, cancel_futures=True)
                break
        rest = tasks[len(futures) :]
        done = [
            ready(task) if future.cancelled() else future.result()
            for task, future in zip(tasks, futures, strict=False)
        ]
        return done + [ready(task) for task in rest]
    finally:
        # On an error, drop the queued tasks so it surfaces promptly.
        pool.shutdown(wait=True, cancel_futures=True)


@partial(jax.jit, static_argnames=("size",))
def _block_in_jax(rows: _A, start: int, size: int) -> _A:
    """Return ``size`` entries of every leaf from ``start``, along the first axis."""
    return jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, start, size), rows)


def _block(rows: _A, start: int, size: int) -> _A:
    """Do the work of :func:`_block_in_jax`, without a program where NumPy reads ``rows``."""
    leaves, tree = jax.tree.flatten(rows)
    found = cpu.views(*leaves)
    if found is None:
        return _block_in_jax(rows, start, size)
    # A JAX array, because NumPy promotes mixed types by other rules.
    parts = [cpu.put(new[start : start + size], like=old) for new, old in zip(found, leaves)]
    return jax.tree.unflatten(tree, parts)


def map_blocks(
    fn: Callable[..., _T],
    operands: tuple[Any, ...],
    rows: Any,
    *,
    bytes_per_task: int,
    size: int | None = None,
) -> _T:
    """Return ``fn(*operands, rows)``, computed on blocks of ``rows`` by several threads.

    Use it for a program that walks independent items, such as resamples, one
    after another. It is one plain call under a JAX transform, off the CPU, and
    when there are too few items or too little memory for two threads.

    Args:
        fn: Returns a pytree of arrays. Entry ``i`` of every output, along the
            first axis, depends only on entry ``i`` of ``rows`` and on ``operands``.
        operands: Arrays that every block reads. ``fn`` must not close over an
            array instead: a traced array would then go unseen into a thread.
        rows: The items, stacked along the first axis of every leaf.
        bytes_per_task: Working memory of one call of ``fn``, whatever the
            number of items.
        size: Items per block. ``None`` makes about three blocks per thread.

    Returns:
        The outputs for all items, in order.
    """
    n = jax.tree.leaves(rows)[0].shape[0]
    arrays = jax.tree.leaves((operands, rows))
    workers = worker_count(bytes_per_task, n // (size or _MIN_BLOCK))
    if workers < 2 or is_traced(*arrays) or not runs_on_cpu(*arrays):
        return fn(*operands, rows)
    size = size or max(_MIN_BLOCK, -(-n // (BLOCKS_PER_WORKER * workers)))
    starts = range(0, n, size)
    # The last block ends at the last item, so it can repeat items of the block
    # before it. All blocks have one size and share one compiled program.
    tasks = [min(start, n - size) for start in starts]
    parts = run_tasks(lambda start: fn(*operands, _block(rows, start, size)), tasks, workers)
    repeated = len(starts) * size - n

    def join(*blocks: Array) -> Array:
        host = [np.asarray(b) for b in blocks]
        joined = np.concatenate([*host[:-1], host[-1][repeated:]])
        return cpu.put(joined, like=blocks[0])

    return jax.tree.map(join, *parts)
