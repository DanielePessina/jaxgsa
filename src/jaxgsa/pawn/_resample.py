"""The PAWN bootstrap for arrays in the CPU's memory.

Nothing in this module is public API. The caller is ``_pawn_bootstrap`` in
:mod:`jaxgsa.pawn._analyze`, which has its own compiled kernel for other devices.

The KS statistic of a class is the largest gap between two empirical distributions, that
of all outputs and that of the class. Both are running sums of draw counts over the rows
in the order of the output. So one pass over the rows of a class gives the statistic. The
pass does the same steps for every resample, because only the counts differ. It therefore
treats a row of counts, one per resample, as one vector.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import cpu
from jaxgsa._core.bootstrap import _draw_row_matrix, chain_keys, draw_width
from jaxgsa._core.threads import run_tasks, usable_cpus, worker_count

# Rows in one step of the pass. Each step costs a few microseconds besides its work.
_STEP = 16

# Resamples and bytes of counts that one call of the kernel takes. The sorted counts of
# one output then stay in the cache for a few thousand rows.
_MAX_RESAMPLES = 256
_MAX_TABLE_BYTES = 2**25

# Fewest resamples in one call if the threads share them. A call costs much the same for
# one resample as for sixteen.
_MIN_RESAMPLES = 16

# Largest N whose exact gaps, at most N * N, fit 32 bits.
_MAX_INT32_N = 46340


class _Slots(NamedTuple):
    """Where the pass of every input reads its rows. It is the same for all outputs.

    The pass of an input has ``N // _STEP + n_classes`` or a few more steps, and no step
    has rows of two classes. A class ends with unused slots if its size is no multiple of
    ``_STEP``. The number of steps depends on no class size, so a program fits all data.

    Attributes:
        label: Class of each row, ``n_classes`` for an excluded row, shape ``(D, N)``.
        slot: Per input, the slots of its rows in class order, without excluded rows.
        unused: Slots without a row at the end of a class.
        source: The slot of the last row of the class of each entry of ``unused``.
        step_class: Class of each step, numbered through all inputs.
        step_first: Whether the step is the first one of its class.
        last_step: Last step of each class, shape ``(D * n_classes,)``.
        n_steps: Steps of all inputs.
    """

    label: np.ndarray
    slot: list[np.ndarray]
    unused: np.ndarray
    source: np.ndarray
    step_class: np.ndarray
    step_first: np.ndarray
    last_step: np.ndarray
    n_steps: int


def _plan(bin_idx: np.ndarray, n_classes: int) -> _Slots:
    """Lay out the rows of every class of every input."""
    N, D = bin_idx.shape
    # NumPy sorts integers of 16 bits or less without comparisons.
    small = np.uint16 if n_classes < 2**16 else np.int64
    label = np.where(bin_idx < 0, n_classes, bin_idx).T.astype(small)
    per_input = -(-N // _STEP) + n_classes
    step_class = np.zeros(D * per_input, dtype=np.int32)
    step_first = np.ones(D * per_input, dtype=bool)
    last_step = np.zeros(D * n_classes, dtype=np.int32)
    slot, unused, source = [], [], []
    for d in range(D):
        sizes = np.bincount(label[d], minlength=n_classes + 1)[:n_classes]
        steps = -(-sizes // _STEP)
        first = d * per_input + np.concatenate([[0], np.cumsum(steps)[:-1]])
        begin = np.cumsum(sizes) - sizes
        slot.append(np.arange(sizes.sum()) + np.repeat(first * _STEP - begin, sizes))
        empty = steps * _STEP - sizes
        end = first * _STEP + sizes
        unused.append(np.repeat(end - (np.cumsum(empty) - empty), empty) + np.arange(empty.sum()))
        source.append(np.repeat(end - 1, empty))
        used = slice(d * per_input, d * per_input + int(steps.sum()))
        step_class[used] = d * n_classes + np.repeat(np.arange(n_classes), steps)
        step_first[used] = False
        step_first[first[steps > 0]] = True
        last_step[d * n_classes : (d + 1) * n_classes] = np.maximum(first + steps - 1, 0)
    return _Slots(
        label=label,
        slot=slot,
        unused=np.concatenate(unused),
        source=np.concatenate(source),
        step_class=step_class,
        step_first=step_first,
        last_step=last_step,
        n_steps=D * per_input,
    )


class _Places(NamedTuple):
    """The rows of one output in the slots of :class:`_Slots`, shape ``(n_steps, _STEP)``.

    Rows are numbered in the order of the output. ``N`` stands for no row.

    Attributes:
        row: The row of each slot.
        through: Last row with the same output, or ``row`` if no outputs are equal.
        ties: ``None`` if no outputs are equal. Otherwise the first row with the same
            output, and whether the slot is the first and the last one of its class with
            that output.
    """

    row: np.ndarray
    through: np.ndarray
    ties: tuple[np.ndarray, np.ndarray, np.ndarray] | None


def _places(y: np.ndarray, slots: _Slots) -> tuple[np.ndarray, _Places]:
    """Sort one output, and put its rows into the slots of every input.

    Returns:
        ``(order, places)``: the rows sorted by value, shape ``(N,)``, and their places.
    """
    N = y.shape[0]
    if y.dtype in (np.float32, np.float64):
        # The compiled programs read a value below the smallest normal number as 0.
        y = np.where(np.abs(y) < np.finfo(y.dtype).tiny, 0, y)
    order = np.argsort(y)
    ordered = y[order]
    row = np.full(slots.n_steps * _STEP, N, dtype=np.int32)
    for label, slot in zip(slots.label, slots.slot, strict=True):
        row[slot] = np.argsort(label[order], kind="stable")[: len(slot)]
    shape = (slots.n_steps, _STEP)
    edge = ordered[1:] != ordered[:-1]
    if edge.all():
        through = row.copy()
        through[slots.unused] = row[slots.source]
        return order, _Places(row.reshape(shape), through.reshape(shape), None)
    group = np.concatenate([[0], np.cumsum(edge)])
    first = np.flatnonzero(np.concatenate([[True], edge]))
    last = np.append(first[1:] - 1, N - 1)
    # One more entry for the slots without a row, which are in no group.
    first_row, last_row = np.append(first[group], N), np.append(last[group], N)
    starts, ends = (np.zeros(row.size, dtype=bool) for _ in range(2))
    for slot in slots.slot:
        # Two neighbours belong together if they share the output and the class.
        own = first_row[row[slot]]
        change = (own[1:] != own[:-1]) | (np.diff(slots.step_class[slot // _STEP]) != 0)
        starts[slot] = np.concatenate([[True], change])[: len(slot)]
        ends[slot] = np.concatenate([change, [True]])[: len(slot)]
    ties = tuple(a.reshape(shape) for a in (first_row[row].astype(np.int32), starts, ends))
    through = last_row[row].astype(np.int32).reshape(shape)
    return order, _Places(row.reshape(shape), through, ties)  # ty: ignore[invalid-argument-type]


@partial(jax.jit, static_argnames=("aggregate", "n_classes", "dtype"))
def _kernel(
    counts: Array,
    in_class: Array,
    order: Array,
    places: _Places,
    steps: tuple[Array, Array, Array],
    aggregate: Callable[[Array], Array],
    n_classes: int,
    dtype: Any,
) -> Array:
    """PAWN indices of one output for a block of resamples.

    With ``n`` draws of a class, the gap at a point is ``|below / N - own / n|``: the
    draws up to the point, of all rows and of the class. ``N * n`` times the gap is an
    integer, so it is exact. Between two points of a class only ``below`` changes. The
    largest gap is therefore at a point of the class, or just before one.

    Args:
        counts: Draws of each row, one column per resample, shape ``(N, R)``.
        in_class: Draws of each class, shape ``(D * n_classes, R)``.
        order: The rows sorted by the output, shape ``(N,)``.
        places: From :func:`_places`.
        steps: ``step_class``, ``step_first`` and ``last_step`` of :class:`_Slots`.
        aggregate: Reduces the KS values over the last axis (static).
        n_classes: Number of classes (static).
        dtype: Dtype of the KS values (static).

    Returns:
        PAWN indices, shape ``(R, D)``.
    """
    N, R = counts.shape
    zero = jnp.zeros((1, R), counts.dtype)
    drawn = jnp.concatenate([counts[order], zero])  # row N stands for no row

    def add(total: Array, row: Array) -> tuple[Array, Array]:
        total = total + row
        return total, total

    # Draws up to and with each row. Row N has none.
    below = jnp.concatenate([jax.lax.scan(add, zero[0], drawn[:-1])[1], zero])

    def step(carry: tuple[Array, ...], item: Any) -> tuple[tuple[Array, ...], Array]:
        place, klass, is_first = item
        n = in_class[klass]
        own, low, high = (jnp.where(is_first, 0, a) for a in carry)
        for i in range(_STEP):
            new = drawn[place.row[i]]
            own = own + new
            at = below[place.through[i]] * n - own * N
            if place.ties is None:
                before = at + new * (N - n)
            else:
                first_row, starts, ends = place.ties
                group = first_row[i]
                before = (below[group] - drawn[group]) * n - (own - new) * N
                at, before = jnp.where(ends[i], at, 0), jnp.where(starts[i], before, 0)
            low, high = jnp.minimum(low, at), jnp.maximum(high, before)
        return (own, low, high), jnp.maximum(high, -low)

    step_class, step_first, last_step = steps
    _, gaps = jax.lax.scan(step, (zero[0],) * 3, (places, step_class, step_first))
    exact = jnp.result_type(float)
    size = jnp.maximum(in_class, 1) * N
    ks = jnp.where(in_class >= 2, gaps[last_step].astype(exact) / size.astype(exact), jnp.nan)
    ks = ks.astype(dtype).reshape(-1, n_classes, R)
    return aggregate(ks.transpose(2, 0, 1))


def _counts(rows: np.ndarray, whole: bool, dtype: Any) -> np.ndarray:
    """Return how often each resample draws each row, shape ``(N, R)``.

    With ``whole``, one more column holds the sample itself.
    """
    R, N = rows.shape
    counts = np.ones((R + whole, N), dtype=dtype)
    for out, drawn in zip(counts, rows, strict=False):
        out[:] = np.bincount(drawn, minlength=N)
    return np.ascontiguousarray(counts.T)


def _class_counts(counts: np.ndarray, label: np.ndarray, n_classes: int) -> np.ndarray:
    """Return the draws of each class of one input, shape ``(n_classes, R)``."""
    order = np.argsort(label, kind="stable")
    sizes = np.bincount(label, minlength=n_classes + 1)
    some = np.flatnonzero(sizes)
    out = np.zeros((n_classes + 1, counts.shape[1]), dtype=counts.dtype)
    out[some] = np.add.reduceat(counts[order], (np.cumsum(sizes) - sizes)[some], axis=0)
    return out[:n_classes]


def fits(N: int) -> bool:
    """Return whether the exact gaps of ``N`` rows fit the integers that JAX has."""
    return N <= _MAX_INT32_N or bool(jax.config.jax_enable_x64)


class Layout(NamedTuple):
    """How :func:`run` divides its work.

    Attributes:
        resamples: Resamples in one call of the kernel.
        threads: Threads at most.
        outputs: Outputs of one call that run at the same time.
        split: Whether the threads share the resamples and not the outputs.
    """

    resamples: int
    threads: int
    outputs: int
    split: bool


def layout(
    shape: tuple[int, int, int], n_classes: int, n_bootstrap: int, slice_chunk_size: int | None
) -> Layout:
    """Divide the work from the number of CPUs and the memory budget.

    Args:
        shape: Rows, inputs and outputs, ``(N, D, M)``.
        n_classes: Number of classes.
        n_bootstrap: Number of resamples.
        slice_chunk_size: The caller's limit on the outputs that run at the same time.
    """
    N, D, M = shape
    itemsize = _integer(N)().itemsize
    size = max(1, min(_MAX_RESAMPLES, n_bootstrap, _MAX_TABLE_BYTES // (N * itemsize)))
    # The counts, their sorted copy and the sums of it, and the largest gap of every step.
    rows = 4 * N + 2 * D * (N // _STEP + 1 + n_classes)
    threads = worker_count(rows * (size + 1) * itemsize, usable_cpus())
    outputs = min(M, threads, slice_chunk_size or threads)
    blocks = min(threads, n_bootstrap // _MIN_RESAMPLES)
    if blocks > outputs == M:
        # Few outputs: more threads have work if they share the resamples.
        return Layout(min(size, -(-n_bootstrap // blocks)), threads, M, True)
    return Layout(size, threads, outputs, False)


def _integer(N: int) -> Any:
    """Return the dtype that holds the exact gaps of ``N`` rows."""
    return np.int32 if N <= _MAX_INT32_N else np.int64


def run(
    bin_idx: np.ndarray,
    Y: np.ndarray,
    key: Any,
    n_bootstrap: int,
    n_classes: int,
    aggregate: Callable[[Array], Array],
    dtype: Any,
    slice_chunk_size: int | None = None,
    like: Any = None,
) -> np.ndarray:
    """Compute PAWN indices of the sample and of row resamples.

    Args:
        bin_idx: Class of each row and input, shape ``(N, D)``, ``-1`` for an excluded row.
        Y: Outputs, shape ``(N, M)``.
        key: PRNG key of the row draws.
        n_bootstrap: Number of resamples, ``R``.
        n_classes: Number of classes.
        aggregate: Reduces KS values over their last axis. It must be the same object in
            every call, because the program is compiled for it.
        dtype: Dtype of the KS values.
        slice_chunk_size: As in :func:`layout`.
        like: The kernel runs on the device of this array (see :func:`jaxgsa._core.cpu.put`).

    Returns:
        PAWN indices, shape ``(R + 1, M, D)``. The first entry is the sample.
    """
    N, D = bin_idx.shape
    M = Y.shape[1]
    integer = _integer(N)
    slots = _plan(bin_idx, n_classes)
    steps = (slots.step_class, slots.step_first, slots.last_step)
    keys = chain_keys(key, n_bootstrap)
    width = draw_width(key, n_bootstrap, N)
    size, threads, outputs, split = layout((N, D, M), n_classes, n_bootstrap, slice_chunk_size)
    if split:
        outputs = 1  # the blocks run in threads, and each one takes its outputs in turn
    out = np.empty((n_bootstrap + 1, M, D), dtype=dtype)

    def sort(m: int) -> tuple[np.ndarray, _Places]:
        return _places(np.ascontiguousarray(Y[:, m]), slots)

    # All blocks need the same few outputs.
    sorted_outputs = run_tasks(sort, range(M), threads) if split else []

    def block(start: int) -> None:
        end = min(start + size, n_bootstrap)
        rows = np.asarray(_draw_row_matrix(keys[start:end], N, width))
        counts = _counts(rows, start == 0, integer)
        in_class = np.concatenate(
            run_tasks(
                lambda label: _class_counts(counts, label, n_classes), list(slots.label), outputs
            )
        )
        shared = cpu.put(counts, like=like), cpu.put(in_class, like=like)

        def column(m: int) -> None:
            order, places = sorted_outputs[m] if split else sort(m)
            found = np.asarray(_kernel(*shared, order, places, steps, aggregate, n_classes, dtype))
            out[start + 1 : end + 1, m] = found[: end - start]
            if start == 0:
                out[0, m] = found[-1]

        run_tasks(column, range(M), outputs)

    starts = range(0, n_bootstrap, size)
    run_tasks(block, starts, threads if split else 1)
    return out
