"""The delta estimator in NumPy, for arrays in the CPU's memory.

:func:`run` returns the numbers of the compiled kernel in
:mod:`jaxgsa.borgonovo._analyze`, up to rounding. With 200 bootstrap resamples it
is 4 to 20 times faster, most of all for many outputs.

The compiled kernel evaluates one Gaussian per sample and grid point, for every class,
input, output and resample. This module writes the kernel density as a Fourier series
instead (Silverman 1982). On an interval of length ``L`` that holds the samples ``y_i``,
the grid and a margin, the density with bandwidth ``h`` is::

    f(g) = 1/L * sum_k c_k * exp(-(h w k)**2 / 2) * Re[exp(i w k g) * conj(S_k)]
    S_k  = sum_i a_i * exp(i w k y_i),    w = 2 pi / L,  c_0 = 1,  c_k = 2

``a_i`` is how often a resample holds sample ``i``, divided by the class size. The sums
``S_k`` are the only part that visits the samples, and they do not contain the
bandwidth. So all resamples share one table of ``exp(i w k y_i)``, and ``S`` is one
matrix product per class. The series stops where the Gaussian factor falls below the
rounding of the dtype, after 20 to 80 terms for an ordinary output.

A resample needs no sort. The original sample is sorted once by the input. The counts of
a resample, summed in that order, give the rank of each of its rows, and a class is an
interval of ranks.

Reference:
    Silverman (1982). Algorithm AS 176: Kernel density estimation using the fast
    Fourier transform. Applied Statistics 31(1):93-99. doi:10.2307/2347084.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from jaxgsa._core import cpu
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.threads import run_tasks, usable_cpus, worker_count
from jaxgsa._core.validation import _zero_variance_mask

__all__ = ["column_block", "run", "sort_inputs"]

# Block sizes of a matrix product. The OpenBLAS copy in NumPy's Linux wheels starts its own
# threads above 262,144 multiplications. Together with the threads here, that made a
# product up to 40 times slower. Apple's library does better with whole matrices.
_SIDE = 32
_INNER = 240

# Most columns, and most working memory, of one batch of densities. A batch that stays in
# the processor's cache is the fastest.
_MAX_BATCH = 64
_BATCH_BYTES = 2 * 2**20

# Most output columns between two reads of the memory budget.
_MAX_COLUMNS = 256

# Fewest resamples of one block, whatever the memory budget.
_MIN_REPLICATES = 32

# Fewest entries of ``R * N * C`` for more than one thread.
_MIN_THREADED = 200_000

# Above so many terms, the resamples are split by their bandwidth. The series never has
# more than the second number of terms, which bounds its memory.
_MANY_TERMS, _MOST_TERMS = 200, 4096

# A variance below this fraction of the mean square it comes from has lost digits.
_CANCELLED_FRACTION = 1e-3

# Rough cost in ns, to choose between the series and the plain sum of Gaussians: one
# multiplication, one entry of the table or of the Gaussian factors, and one Gaussian.
_COST_PRODUCT, _COST_TABLE, _COST_GAUSSIAN = 0.05, 6.0, 6.0


def _is_accelerate() -> bool:
    """Return whether NumPy multiplies matrices with Apple's Accelerate library."""
    try:
        config: Any = np.show_config(mode="dicts")
        return "accelerate" in config["Build Dependencies"]["blas"]["name"].lower()
    except (KeyError, TypeError):
        return False


_WHOLE_PRODUCTS = _is_accelerate()


class _Buffers(threading.local):
    """Arrays that each thread reuses.

    The first write to new memory is slow, and it is slower in several threads. That took
    more time than the computation.
    """

    def __init__(self) -> None:
        self._held: dict[str, np.ndarray] = {}

    def take(self, name: str, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        """Return an array with any content. The next call with ``name`` reuses its memory."""
        size = math.prod(shape) * np.dtype(dtype).itemsize
        held = self._held.get(name)
        if held is None or held.size < size:
            held = self._held[name] = np.empty(size, np.uint8)
        return held[:size].view(dtype).reshape(shape)


@dataclass(frozen=True)
class _Settings:
    """The static settings of the estimator.

    Attributes:
        grid_size: Number of output-grid points.
        bandwidth: Returns the bandwidth factor for a class size.
        tol: A class is degenerate below this fraction of the full-sample bandwidth.
        floor: Returns the bandwidth of a degenerate class, from the full-sample
            bandwidth and the grid step.
        dtype: Precision of the densities, float32 or float64.
        buffers: Working memory.
    """

    grid_size: int
    bandwidth: Callable[[np.ndarray], np.ndarray]
    tol: float
    floor: Callable[[np.ndarray, np.ndarray], np.ndarray]
    dtype: Any
    buffers: _Buffers

    @property
    def itemsize(self) -> int:
        """Bytes per number of a density."""
        return np.dtype(self.dtype).itemsize

    @property
    def reach(self) -> float:
        """Bandwidths after which a Gaussian, and its Fourier transform, is rounding."""
        return 6.0 if self.dtype == np.float32 else 8.6


def _product(a: np.ndarray, b: np.ndarray, buffers: _Buffers, name: str) -> np.ndarray:
    """Return ``a @ b`` for stacks of matrices, on the calling thread.

    Args:
        a: Shape ``(B, n, p)`` or ``(1, n, p)``. It is read in the dtype of ``b``.
        b: Shape ``(B, p, m)``.
        buffers: Working memory.
        name: Name of the buffer that holds the result.

    Returns:
        Shape ``(B, n, m)``, in the dtype of ``b``.
    """
    B, p, m = b.shape
    n = a.shape[1]
    rows, cols = (1, 1) if _WHOLE_PRODUCTS else (-(-n // _SIDE), -(-m // _SIDE))
    height, width = -(-n // rows), -(-m // cols)
    shape = (B, rows * height, cols * width)
    total = buffers.take(name, shape, b.dtype)
    for start in range(0, p, _INNER):
        left = a[:, :, start : start + _INNER].astype(b.dtype, copy=False)
        right = b[:, start : start + _INNER]
        inner = right.shape[1]
        if rows * height != n:
            padded = buffers.take("left", (len(left), rows * height, inner), b.dtype)
            padded[:, :n], padded[:, n:] = left, 0.0
            left = padded
        if cols * width != m:
            padded = buffers.take("right", (B, inner, cols * width), b.dtype)
            padded[..., :m], padded[..., m:] = right, 0.0
            right = padded
        into = total if start == 0 else buffers.take("part", shape, b.dtype)
        np.matmul(
            left.reshape(len(left), rows, 1, height, inner),
            right.reshape(B, 1, inner, cols, width).swapaxes(2, 3),
            out=into.reshape(B, rows, height, cols, width).swapaxes(2, 3),
        )
        if start:
            total += into
    return total[:, :n, :m]


def _terms(count: int) -> int:
    """Round a number of terms up, so that the blocks of :func:`_product` need no padding."""
    blocks = -(-2 * count // _SIDE)
    width = -(-2 * count // blocks)
    return blocks * (width + width % 2) // 2


def _powers(angle: np.ndarray, terms: int, dtype: Any, buffers: _Buffers) -> np.ndarray:
    """Return the cosines and sines of ``k * angle`` for ``k < terms``.

    The table comes from products of entries, each at most ``log2(terms)`` steps from the
    first one, because a product is much faster than a sine.

    Args:
        angle: Angles, shape ``(..., p)``.
        terms: Number of terms.
        dtype: Precision of the result.
        buffers: Working memory. The result is overwritten by the next call.

    Returns:
        Shape ``(..., p, 2 * terms)``: cosine and sine of each term, next to each other.
    """
    kind = np.result_type(dtype, np.complex64)
    table = buffers.take("table", (*angle.shape, terms), kind)
    table[..., 0] = 1.0
    if terms > 1:
        table[..., 1] = np.exp(1j * angle)
    done = 2
    while done < terms:
        more = min(done - 1, terms - done)
        first = table[..., 1 : more + 1]
        np.multiply(first, table[..., done - 1, None], out=table[..., done : done + more])
        done += more
    return table.view(dtype)


def _series(
    weights: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
    h: np.ndarray,
    period: np.ndarray,
    terms: int,
    settings: _Settings,
) -> np.ndarray:
    """Return a batch of the densities of :func:`_densities`, from the Fourier series.

    Args:
        weights: Weights ``(R, P)``.
        y: Samples ``(B, P)``, near 0.
        grid: Output grids ``(B, G)``.
        h: Bandwidths ``(B, R)``.
        period: Length of the interval of each density, ``(B,)``.
        terms: Number of terms.
        settings: The static settings.

    Returns:
        Shape ``(B, R, G)``. The next call overwrites it.
    """
    dtype, buffers = settings.dtype, settings.buffers
    B, R = h.shape
    step = (2.0 * math.pi / period)[:, None]
    # In blocks of samples, so that the table stays in the processor's cache.
    sums = buffers.take("sums", (B, R, 2 * terms), dtype)
    sums[...] = 0.0
    for start in range(0, y.shape[1], _INNER):
        some = slice(start, start + _INNER)
        table = _powers(y[:, some] * step, terms, dtype, buffers)
        sums += _product(weights[None, :, some], table, buffers, "product")
    factor = buffers.take("factor", (B, R, terms), dtype)
    np.multiply((h * step)[..., None].astype(dtype), np.arange(terms, dtype=dtype), out=factor)
    np.square(factor, out=factor)
    factor *= -0.5
    np.exp(factor, out=factor)
    factor *= (2.0 / period).astype(dtype)[:, None, None]
    factor[..., 0] *= 0.5
    pairs = sums.reshape(B, R, terms, 2)
    pairs *= factor[..., None]
    G = grid.shape[1]
    found = buffers.take("density", (B, R, G), dtype)
    for start in range(0, G, _INNER):
        some = slice(start, start + _INNER)
        table = _powers(grid[:, some] * step, terms, dtype, buffers).swapaxes(1, 2)
        found[..., some] = _product(sums, table, buffers, "product")
    return found


def _gaussians(
    weights: np.ndarray, y: np.ndarray, grid: np.ndarray, h: np.ndarray, buffers: _Buffers
) -> np.ndarray:
    """Return the densities of one output, shape ``(R, G)``, from one Gaussian per pair."""
    R, G = h.shape[0], grid.shape[0]
    found = np.zeros((R, G))
    at_once = max(1, _BATCH_BYTES // (8 * G * min(len(y), _INNER)))
    for start in range(0, len(y), _INNER):
        some = slice(start, start + _INNER)
        distance = grid[:, None] - y[some]
        for r in range(0, R, at_once):
            width = h[r : r + at_once, None, None]
            u = buffers.take("pairs", (len(width), *distance.shape), np.float64)
            # A bandwidth near 0 gives an infinite square, and a Gaussian of 0.
            with np.errstate(over="ignore"):
                np.divide(distance, width, out=u)
                np.square(u, out=u)
            u *= -0.5
            np.exp(u, out=u)
            u *= weights[r : r + at_once, None, some]
            found[r : r + at_once] += u.sum(axis=-1)
    return found / (h[:, None] * math.sqrt(2.0 * math.pi))


def _by_bandwidth(h: np.ndarray) -> list[np.ndarray]:
    """Split the resamples into groups whose bandwidths differ by a factor of 4 at most."""
    order = np.argsort(h, kind="stable")
    level = np.floor(np.log2(h[order] / h[order[0]]) / 2.0)
    return np.split(order, np.flatnonzero(np.diff(level)) + 1)


def _densities(
    weights: np.ndarray, y: np.ndarray, grid: np.ndarray, h: np.ndarray, settings: _Settings
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield the weighted sums of Gaussians for every output, in batches of outputs.

    Args:
        weights: How often each resample holds each sample, ``(R, P)``.
        y: Samples ``(P, C)``.
        grid: Output grids ``(C, G)``.
        h: Bandwidths ``(R, C)``. A density with bandwidth 0 has no meaning.
        settings: The static settings.

    Yields:
        The outputs of a batch, ``(B,)``, and
        ``sum_i weights[r, i] * N(grid[g]; y[i], h[r])``, shape ``(B, R, G)``. The next
        batch overwrites it.
    """
    P = y.shape[0]
    R, G = weights.shape[0], grid.shape[1]
    # For a bandwidth 0, one that adds no terms.
    largest = h.max(axis=0)
    h = np.where(h > 0, h, np.where(largest > 0, largest, 1.0))
    low, high = y.min(axis=0), y.max(axis=0)
    margin = settings.reach * h.max(axis=0)
    # Beyond the margin a density is 0. A copy of the samples one period away must be a
    # margin away from every grid point that is read.
    first, last = np.maximum(grid[:, 0], low - margin), np.minimum(grid[:, -1], high + margin)
    period = np.maximum(high, last) - np.minimum(low, first) + margin
    counts = settings.reach * period / (2.0 * math.pi * h.min(axis=0))
    # Many terms come from resamples without an extreme sample that others hold: their
    # bandwidth is narrow, and the samples lie far apart. Apart, both need few terms.
    split = (counts > _MANY_TERMS) & (largest > 4.0 * h.min(axis=0))
    for c in np.flatnonzero(split):
        found = np.empty((1, R, G), settings.dtype)
        for group in _by_bandwidth(h[:, c]):
            held = weights[group]
            some = np.flatnonzero(held.any(axis=0))
            if not len(some):
                found[0, group] = 0.0
                continue
            parts = _densities(
                held[:, some], y[some, c : c + 1], grid[c : c + 1], h[group, c : c + 1], settings
            )
            for _, values in parts:
                found[0, group] = values[0]
        yield np.array([c]), found
    # The series costs its products, the table and the factors. A very narrow bandwidth
    # needs so many terms that one Gaussian per pair is faster.
    of_series = counts * (2.0 * R * (P + G) * _COST_PRODUCT + (P + G + R) * _COST_TABLE)
    series = (of_series <= _COST_GAUSSIAN * R * float(P) * G) & (counts <= _MOST_TERMS)
    for c in np.flatnonzero(~series & ~split):
        found = _gaussians(weights, y[:, c], grid[c], h[:, c], settings.buffers)
        yield np.array([c]), found[None].astype(settings.dtype)
    order = np.flatnonzero(series & ~split)
    order = order[np.argsort(counts[order], kind="stable")]
    centre = 0.5 * (low + high)
    start = 0
    while start < len(order):
        most = _terms(int(counts[order[start]]) + 2)
        each = settings.itemsize * max(R, min(P, _INNER)) * max(G, 2 * most)
        batch = order[start : start + min(max(_BATCH_BYTES // each, 1), _MAX_BATCH)]
        # Outputs with a similar number of terms, because a batch shares the largest.
        batch = batch[counts[batch] <= 1.25 * counts[batch[0]] + 4.0]
        start += len(batch)
        terms = _terms(int(counts[batch[-1]]) + 2)
        shift = centre[batch, None]
        grids = grid[batch]
        near = y[:, batch].T - shift
        found = _series(
            weights, near, grids - shift, h[:, batch].T, period[batch], terms, settings
        )
        outside = (grids < first[batch, None]) | (grids > last[batch, None])
        if outside.any():
            found *= ~outside[:, None, :]
        yield batch, found


@dataclass(frozen=True)
class _Columns:
    """A block of output columns, and their statistics in every resample.

    Attributes:
        y: Scaled and centred outputs ``(N, C)``, float64.
        grid: Output grids ``(C, G)``.
        mean: Mean of each resample, ``(R, C)``.
        variance: Variance of each resample, ``(R, C)``. It divides by ``N``.
        h: Full-sample bandwidth ``(R, C)``, 0 for a constant resample.
        density: Full-sample densities ``(C, R, G)``.
    """

    y: np.ndarray
    grid: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    h: np.ndarray
    density: np.ndarray


def _moments(
    weights: np.ndarray, y: np.ndarray, size: np.ndarray, buffers: _Buffers
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and the variance of each output in each resample, ``(R, C)``.

    Args:
        weights: How often each resample holds each sample, ``(R, P)``.
        y: Samples ``(P, C)``.
        size: Rows of each resample, ``(R,)``.
        buffers: Working memory.

    Returns:
        The mean, and the mean squared deviation. The deviation is 0 for a resample that
        holds one value only.
    """
    size = np.maximum(size, 1.0)[:, None]
    centre = 0.5 * (y.min(axis=0) + y.max(axis=0))
    near = y - centre
    mean = _product(weights[None], near[None], buffers, "mean")[0] / size
    square = _product(weights[None], (near * near)[None], buffers, "square")[0] / size
    variance = np.maximum(square - mean * mean, 0.0)
    mean += centre
    # The difference loses its digits in a resample far from the centre, such as one
    # without an extreme sample that others hold. The rows that a resample does not hold
    # have weight 0 below, so they add no rounding.
    cancelled = (variance <= _CANCELLED_FRACTION * square) & (square > 0)
    at_once = max(1, _BATCH_BYTES // (8 * len(y)))
    for c, some in (
        (c, rows[start : start + at_once])
        for c in np.flatnonzero(cancelled.any(axis=0))
        for rows in [np.flatnonzero(cancelled[:, c])]
        for start in range(0, len(rows), at_once)
    ):
        held, column = weights[some].astype(np.float64), y[:, c]
        exact = (held * column).sum(axis=1) / size[some, 0]
        apart = column - exact[:, None]
        step = (held * apart).sum(axis=1) / size[some, 0]
        mean[some, c] = exact + step
        apart -= step[:, None]
        variance[some, c] = (held * apart * apart).sum(axis=1) / size[some, 0]
        one_value = np.where(held > 0, column, -np.inf).max(axis=1) == np.where(
            held > 0, column, np.inf
        ).min(axis=1)
        variance[some[one_value], c] = 0.0
    return mean, variance


def _spread(variance: np.ndarray, size: np.ndarray, settings: _Settings) -> np.ndarray:
    """Return the bandwidths for mean squared deviations ``(R, C)`` and sizes ``(R,)``."""
    size = np.maximum(size, 1.0)[:, None]
    return settings.bandwidth(size) * np.sqrt(variance * size / np.maximum(size - 1.0, 1.0))


def _full_sample(counts: np.ndarray, y: np.ndarray, settings: _Settings, workers: int) -> _Columns:
    """Return the statistics and densities of whole resamples.

    Args:
        counts: How often each resample holds each sample, ``(R, N)``.
        y: Scaled and centred outputs ``(N, C)``.
        settings: The static settings.
        workers: Threads.
    """
    R, N = counts.shape
    C, G = y.shape[1], settings.grid_size
    low, high = y.min(axis=0), y.max(axis=0)
    grid = low[:, None] + np.linspace(0.0, 1.0, G) * (high - low)[:, None]
    size = np.full(R, float(N))
    density = np.empty((C, R, G), settings.dtype)

    def one(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        some = y[:, columns]
        mean, variance = _moments(counts, some, size, settings.buffers)
        h = _spread(variance, size, settings)
        for batch, values in _densities(counts, some, grid[columns], h, settings):
            density[columns[batch]] = values / N
        return mean, variance, h

    parts = np.array_split(np.arange(C), min(C, 4 * workers))
    done = run_tasks(one, parts, workers)
    mean, variance, h = (np.concatenate(a, axis=1) for a in zip(*done, strict=True))
    return _Columns(y, grid, mean, variance, h, density)


def _class_terms(
    weights: np.ndarray, size: np.ndarray, rows: np.ndarray, block: _Columns, settings: _Settings
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return what one class adds to delta and to the variance of the class means.

    Args:
        weights: How often each resample holds each of ``rows`` in the class, ``(R, P)``.
        size: Class size in each resample, ``(R,)``.
        rows: Samples that the class holds in at least one resample, ``(P,)``.
        block: The output columns.
        settings: The static settings.

    Returns:
        ``(delta, variance, floored)``, each ``(R, C)``. The last one tells whether the
        bandwidth was raised, because the grid cannot resolve the class.
    """
    y = block.y[rows]
    mean, variance = _moments(weights, y, size, settings.buffers)
    h = _spread(variance, size, settings)
    step = block.grid[:, 1] - block.grid[:, 0]
    floored = (size[:, None] > 0) & (h < settings.tol * block.h)
    h = np.where(floored, settings.floor(block.h, step), h)
    share = (size / block.y.shape[0])[:, None]
    scale = np.where(h > 0, 1.0 / np.maximum(size, 1.0)[:, None], 0.0).astype(settings.dtype)
    distance = np.empty(h.shape)
    exact = settings.buffers.take("weights", weights.shape, settings.dtype)
    exact[...] = weights
    for batch, values in _densities(exact, y, block.grid, h, settings):
        values *= scale[:, batch].T[..., None]
        values -= block.density[batch]
        np.abs(values, out=values)
        area = values.sum(axis=-1, dtype=np.float64) - 0.5 * (values[..., 0] + values[..., -1])
        distance[:, batch] = (area * step[batch, None]).T
    return 0.5 * share * distance, share * (mean - block.mean) ** 2, floored


@dataclass(frozen=True)
class _Input:
    """One input column: its samples in order, and where its classes begin.

    Attributes:
        order: Samples sorted by the input, ``(N,)``.
        edges: The first rank of each class and ``N``, ``(M + 1,)``. For a categorical
            input, the first sorted sample of each level.
        categorical: Whether a class is a level, not an interval of ranks.
        tied: Dense rank of each sample if two samples share a value, or ``None``.
    """

    order: np.ndarray
    edges: np.ndarray
    categorical: bool
    tied: np.ndarray | None

    def classes(
        self, counts: np.ndarray, resamples: np.ndarray
    ) -> Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Return a function that gives the weights, the sizes and the samples of a class.

        Args:
            counts: How often each resample holds each sample, ``(R, N)``.
            resamples: The rows of each resample, ``(R, N)``.

        Returns:
            The function. For class ``m`` it returns the ``weights``, the ``size`` and
            the ``rows`` that :func:`_class_terms` takes.
        """
        if self.categorical:
            return lambda m: self._level(m, counts)
        if self.tied is not None:
            places = self._places(self.tied, resamples)
            return lambda m: self._tied_class(m, places)
        ends = np.cumsum(counts[:, self.order], axis=1, dtype=np.int32)
        reach = ends.min(axis=0), ends.max(axis=0)
        return lambda m: self._interval(m, ends, reach)

    def _level(self, m: int, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a level of a categorical input."""
        rows = self.order[self.edges[m] : self.edges[m + 1]]
        weights = counts[:, rows]
        return weights, weights.sum(axis=1, dtype=np.float64), rows

    def _interval(
        self, m: int, ends: np.ndarray, reach: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the class of the ranks from ``edges[m]`` to ``edges[m + 1]``.

        Args:
            m: The class.
            ends: The sums of the counts in sorted order, ``(R, N)``.
            reach: The lowest and the highest sum over the resamples, ``(N,)`` twice.
        """
        first, last = int(self.edges[m]), int(self.edges[m + 1])
        # Sorted sample i holds the ranks from ends[i - 1] to ends[i].
        a = int(np.searchsorted(reach[1], first, side="right"))
        b = int(np.searchsorted(reach[0], last, side="left")) + 1
        some = ends[:, a:b]
        before = np.zeros_like(some)
        before[:, 1:] = some[:, :-1]
        if a:
            before[:, 0] = ends[:, a - 1]
        held = np.minimum(some, last) - np.maximum(before, first)
        weights = np.maximum(held, 0).astype(np.float32)
        return weights, np.full(len(ends), float(last - first)), self.order[a:b]

    def _places(self, tied: np.ndarray, resamples: np.ndarray) -> np.ndarray:
        """Return the place in ``order`` of each row of each resample, sorted by the input.

        Equal values keep the order in which the resample holds them, as in the compiled
        kernel. A sum of counts cannot know that order.
        """
        N = len(self.order)
        place = np.empty(N, np.int64)
        place[self.order] = np.arange(N)
        keys = np.sort(tied[resamples] * N + np.arange(N), axis=1)
        return np.take_along_axis(place[resamples], keys % N, axis=1)

    def _tied_class(self, m: int, places: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return a class of an input with equal values, from :meth:`_places`."""
        some = places[:, self.edges[m] : self.edges[m + 1]]
        a, b = int(some.min()), int(some.max()) + 1
        R, size = some.shape
        flat = (some - a + np.arange(R)[:, None] * (b - a)).ravel()
        weights = np.bincount(flat, minlength=R * (b - a)).reshape(R, b - a)
        return weights.astype(np.float32), np.full(R, float(size)), self.order[a:b]


def sort_inputs(X: np.ndarray, n_classes: int, levels: dict[int, int]) -> list[_Input]:
    """Sort each input column and place its class edges.

    Args:
        X: Input samples ``(N, D)``.
        n_classes: Number of equal-frequency classes of a continuous input.
        levels: Level count of each categorical input, by its column.
    """
    N = X.shape[0]
    ranks = (np.arange(n_classes + 1, dtype=np.int64) * N) // n_classes
    found = []
    for d in range(X.shape[1]):
        order = np.argsort(X[:, d], kind="stable")
        ordered = X[order, d]
        if d in levels:
            edges = np.searchsorted(ordered, np.arange(levels[d]))
            found.append(_Input(order, np.append(edges, N), True, None))
            continue
        steps = ordered[1:] != ordered[:-1]
        if ordered.dtype.kind == "f":
            # NaN values come last and count as equal, as in the compiled kernel.
            steps &= ~(np.isnan(ordered[1:]) & np.isnan(ordered[:-1]))
        tied = None
        if not steps.all():
            tied = np.empty(N, np.int64)
            tied[order] = np.concatenate([[0], np.cumsum(steps)])
        found.append(_Input(order, ranks, False, tied))
    return found


def _scaled(Y: np.ndarray) -> np.ndarray:
    """Return the columns in float64, centred, with a spread between 0.5 and 1.

    Both scales are powers of 2, so they round nothing. Delta and S1 do not depend on
    them, and the squares below can then neither overflow nor underflow.
    """
    y = Y.astype(np.float64)
    y = np.ldexp(y, -np.frexp(np.abs(y).max(axis=0))[1])
    y -= y.mean(axis=0)
    return np.ldexp(y, -np.frexp(y.max(axis=0) - y.min(axis=0))[1])


def _block(
    y: np.ndarray, resamples: np.ndarray, inputs: Sequence[_Input], settings: _Settings
) -> tuple[np.ndarray, np.ndarray, _Columns, np.ndarray]:
    """Return delta and the variance of the class means, for some columns and resamples.

    Args:
        y: Scaled and centred outputs ``(N, C)``.
        resamples: The rows of each resample, ``(R, N)``.
        inputs: The input columns.
        settings: The static settings.

    Returns:
        ``(delta, variance, columns, floored)``: ``(R, C, D)`` twice, the full-sample
        statistics, and per column whether a class had its bandwidth raised.
    """
    N, C = y.shape
    R = len(resamples)
    counts = np.empty((R, N), np.float32)
    for r, rows in enumerate(resamples):
        counts[r] = np.bincount(rows, minlength=N)
    # Starting threads costs more than a small block takes.
    # The buffers of a thread, for a fine grid and for many terms.
    per_thread = 4 * _BATCH_BYTES + 32 * R * (settings.grid_size + _MANY_TERMS)
    threads = worker_count(per_thread, usable_cpus() if R * N * C >= _MIN_THREADED else 1)
    block = _full_sample(counts, y, settings, threads)
    delta, variance = np.zeros((R, C, len(inputs))), np.zeros((R, C, len(inputs)))
    floored = np.zeros(C, dtype=bool)
    for d, one_input in enumerate(inputs):
        members = one_input.classes(counts, resamples)

        def one_class(m: int, members: Any = members) -> tuple[np.ndarray, ...]:
            weights, size, rows = members(m)
            return _class_terms(weights, size, rows, block, settings)

        some = np.flatnonzero(np.diff(one_input.edges)).tolist()
        for of_delta, of_means, raised in run_tasks(one_class, some, threads):
            delta[..., d] += of_delta
            variance[..., d] += of_means
            floored |= raised.any(axis=0)
    return delta, variance, block, floored


def _replicates_at_once(n_rows: int) -> int:
    """Return how many resamples :func:`run` holds in memory at a time."""
    # A resample holds its counts and their sums, and the sort keys for equal inputs.
    return max(_MIN_REPLICATES, get_memory_budget() // (96 * n_rows))


def column_block(
    n_rows: int, n_replicates: int, grid_size: int, itemsize: int, n_classes: int
) -> int:
    """Return how many output columns :func:`run` takes at a time, from the memory budget."""
    # The outputs with one temporary, the full-sample densities, and the terms of each class.
    at_once = min(n_replicates, _replicates_at_once(n_rows))
    each = 16 * n_rows + at_once * (grid_size * itemsize + n_classes * 17)
    return int(max(1, min(_MAX_COLUMNS, get_memory_budget() // (2 * each))))


def run(
    Y: np.ndarray,
    resamples: np.ndarray,
    inputs: Sequence[_Input],
    *,
    grid_size: int,
    bandwidth: Callable[[np.ndarray], np.ndarray],
    degenerate_tol: float,
    degenerate_floor: Callable[[np.ndarray, np.ndarray], np.ndarray],
    slice_chunk_size: int | None,
    dtype: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the plug-in delta and S1 of every resample.

    Args:
        Y: Outputs ``(N, C)``.
        resamples: The rows of each resample, ``(R, N)``.
        inputs: The input columns, from :func:`sort_inputs`.
        grid_size: Number of output-grid points.
        bandwidth: Returns the bandwidth, as a fraction of the standard deviation, for
            an array of sample sizes.
        degenerate_tol: A class is degenerate below this fraction of the full-sample
            bandwidth.
        degenerate_floor: Returns the bandwidth of a degenerate class, from the
            full-sample bandwidth ``(R, C)`` and the grid step ``(C,)``.
        slice_chunk_size: Most output columns at a time, or ``None`` for the memory
            budget.
        dtype: Precision of the densities and of the results.

    Returns:
        ``(delta, S1, degenerate, floored)``: ``(R, C, D)`` twice, ``(R, C)`` and
        ``(C,)``, as ``_run_delta_kernel`` returns them.
    """
    N, C = Y.shape
    R, D = resamples.shape[0], len(inputs)
    settings = _Settings(
        grid_size, bandwidth, degenerate_tol, degenerate_floor, np.dtype(dtype).type, _Buffers()
    )
    delta = np.zeros((R, C, D), settings.dtype)
    s1 = np.zeros((R, C, D), settings.dtype)
    degenerate = np.zeros((R, C), dtype=bool)
    floored = np.zeros(C, dtype=bool)

    found = cpu.column_range(Y)
    if found is None:
        raise ValueError("jaxgsa.borgonovo: the outputs are empty.")
    finite = np.isfinite(found.low) & np.isfinite(found.high)
    # A NaN or an infinity makes every index of its column NaN, in every resample.
    delta[:, ~finite] = np.nan
    s1[:, ~finite] = np.nan
    flat = found.zero_variance()
    flat = np.asarray(_zero_variance_mask(cpu.put(Y))) if flat is None else flat
    degenerate[:, finite & flat] = True

    left = np.flatnonzero(finite & ~flat)
    at_once = _replicates_at_once(N)
    most = max(len(x.edges) - 1 for x in inputs)
    width = slice_chunk_size or column_block(N, R, grid_size, settings.itemsize, most)
    for first in range(0, len(left), width):
        columns = left[first : first + width]
        # An integer beyond the digits of the dtype is rounded, as in the compiled kernel.
        y = _scaled(Y[:, columns].astype(settings.dtype))
        for start in range(0, R, at_once):
            rows = resamples[start : start + at_once]
            d, v, block, raised = _block(y, rows, inputs, settings)
            into = np.ix_(np.arange(start, start + len(rows)), columns)
            empty = block.h == 0
            safe = np.where(empty, 1.0, block.variance)
            delta[into] = np.where(empty[..., None], 0.0, d)
            s1[into] = np.where(empty[..., None], 0.0, v / safe[..., None])
            degenerate[into] = empty
            floored[columns] |= raised
    return delta, s1, degenerate, floored
