"""The small steps around the kernels, in NumPy, for arrays in the CPU's memory.

Nothing in this module is public API. See :mod:`jaxgsa._core`.

A compiled JAX program costs at least 8 ms on its first call, however little it
computes. The small steps of one analysis would make 25 to 45 such programs, and on a
small problem that is most of the first call. NumPy reads a CPU array without a copy and compiles
nothing. For the scans and the intervals here it is also as fast as the compiled
program, or faster, at every size.

:func:`view` decides: it returns ``None`` for a traced array and for an array on another
device, and the caller then uses its JAX version.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from scipy.special import ndtri

__all__ = [
    "Range",
    "chain_keys",
    "children",
    "column_range",
    "concatenate",
    "dropped_draws",
    "interval_ends",
    "nan_mean",
    "native",
    "placed",
    "put",
    "readable",
    "seed_key",
    "shuffle_keys",
    "split_keys",
    "threefry_data",
    "view",
    "views",
]

_KINDS = frozenset("fiub")


def native(a: Any) -> Any:
    """Return a NumPy array in native byte order, without copying an ordinary one.

    JAX ignores the byte order of a NumPy dtype on a cache hit, so a big-endian
    array can reach a compiled program as native bytes. Convert it once at the
    boundary; arrays that are already native, and JAX arrays and tracers, come
    back as the same object.

    Args:
        a: Any value passed as an input.

    Returns:
        The value, or a native-byte-order copy of a non-native NumPy array.
    """
    dtype = getattr(a, "dtype", None)
    if isinstance(a, np.ndarray) and dtype is not None and dtype.kind in "fiubc":
        if not dtype.isnative:
            return a.astype(dtype.newbyteorder("="))
    return a


def view(a: Any) -> np.ndarray | None:
    """Return ``a`` as a read-only NumPy array without a copy, or ``None``.

    Args:
        a: A JAX or NumPy array.

    Returns:
        The view. ``None`` for a tracer, for an array that is not on one CPU device,
        and for a dtype that NumPy does not know, such as ``bfloat16``.
    """
    if isinstance(a, np.ndarray):
        return a if a.dtype.kind in _KINDS else None
    if not isinstance(a, jax.Array) or isinstance(a, Tracer):
        return None
    if getattr(a.dtype, "kind", None) not in _KINDS:
        return None
    devices = a.devices()
    if len(devices) != 1 or next(iter(devices)).platform != "cpu":
        return None
    return np.asarray(a)


def views(*arrays: Any) -> tuple[np.ndarray, ...] | None:
    """Return :func:`view` of every array, or ``None`` if one of them has none."""
    found = tuple(view(a) for a in arrays)
    return None if any(a is None for a in found) else found  # ty: ignore[invalid-return-type]


def readable(a: Any) -> Any:
    """Return :func:`view` of ``a``, or ``a`` itself if it has none.

    Indexing, ``reshape`` and :func:`concatenate` then work on both, and compile nothing
    for an array in the CPU's memory.
    """
    found = view(a)
    return a if found is None else found


def concatenate(parts: list[Any], axis: int = 0) -> Any:
    """Join arrays, in NumPy if all of them are NumPy arrays."""
    if len(parts) == 1:
        return parts[0]
    xp = np if all(isinstance(a, np.ndarray) for a in parts) else jnp
    return xp.concatenate(parts, axis=axis)


def put(values: Any, like: Any = None) -> Array:
    """Bring a NumPy array onto the device of ``like``, without a compiled program.

    Args:
        values: The values. Their dtype must be one that JAX keeps. A JAX array comes
            back as it is.
        like: An array whose device the result gets. Only a committed JAX array on one
            device has one; the result is otherwise free to move.
    """
    if isinstance(values, jax.Array):
        return values
    return jax.device_put(values, next(iter(like.devices())) if _is_placed(like) else None)


def _is_placed(a: Any) -> bool:
    """Return whether ``a`` is a JAX array that the caller put on one device."""
    if not isinstance(a, jax.Array) or isinstance(a, Tracer):
        return False
    return bool(getattr(a, "committed", False)) and len(a.devices()) == 1


def placed(*arrays: Any) -> Any:
    """Return the first array that has a device for :func:`put`, or ``None``."""
    return next((a for a in arrays if _is_placed(a)), None)


@dataclass(frozen=True)
class Range:
    """The lowest and the highest value of each column, NaN for a column with a NaN.

    Attributes:
        low: Lowest values, shape ``(S,)``.
        high: Highest values, shape ``(S,)``.
        rows: Number of rows.
    """

    low: np.ndarray
    high: np.ndarray
    rows: int

    @property
    def finite(self) -> bool:
        """Whether every value of the array is finite."""
        return bool(np.isfinite(self.low).all() and np.isfinite(self.high).all())

    def zero_variance(self) -> np.ndarray | None:
        """Return which columns are constant, or ``None`` if the range cannot decide.

        A column with a spread ``s`` has a value at least ``s / 2`` from any mean, so its
        variance is at least ``s**2 / (4 N)``. The range decides unless that bound is so
        small that the variance could vanish in the dtype.
        """
        constant = self.low == self.high
        if self.low.dtype.kind in "iu":
            # The variance of integers is a float one, and large neighbours can round
            # to one float32 value.
            small = np.maximum(np.abs(self.low.astype(float)), np.abs(self.high.astype(float)))
            return None if (~constant & (small >= 2.0**24)).any() else constant
        if self.low.dtype.kind != "f":
            return constant
        with np.errstate(over="ignore", invalid="ignore"):
            spread = self.high.astype(np.float64) - self.low.astype(np.float64)
        limit = np.sqrt(8.0 * self.rows * float(np.finfo(self.low.dtype).tiny))
        return None if (~constant & (spread < limit)).any() else constant


def column_range(a: Any) -> Range | None:
    """Return the range of each column of ``a``, with the axes after the first flattened.

    Args:
        a: Array, samples first.

    Returns:
        The range, or ``None`` where :func:`view` gives ``None`` and for an empty array.
    """
    found = view(a)
    if found is None or not found.size:
        return None
    flat = found.reshape(found.shape[0], -1)
    if 1 < flat.shape[1] <= 16:
        # NumPy reduces a few long columns faster one at a time.
        columns = flat.T
        low = np.array([c.min() for c in columns], dtype=flat.dtype)
        high = np.array([c.max() for c in columns], dtype=flat.dtype)
    else:
        low, high = flat.min(axis=0), flat.max(axis=0)
    return Range(low, high, flat.shape[0])


def _nan_moments(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the draws in float64 with 0 for NaN, the NaN mask, the counts and the means."""
    values = draws.astype(np.float64)
    nan = np.isnan(values)
    values[nan] = 0.0
    count = np.asarray(draws.shape[0] - nan.sum(axis=0), dtype=np.float64)
    with np.errstate(all="ignore"):
        return values, nan, count, values.sum(axis=0) / np.where(count > 0, count, np.nan)


def nan_mean(draws: np.ndarray) -> np.ndarray:
    """Return the mean over the first axis without the NaN values, in the dtype of ``draws``."""
    with np.errstate(over="ignore"):
        return np.asarray(_nan_moments(draws)[3].astype(draws.dtype))


def interval_ends(
    estimate: np.ndarray,
    draws: np.ndarray,
    *,
    conf_level: float,
    ci_method: Literal["quantile", "gaussian"],
) -> np.ndarray:
    """Return the ``[lower, upper]`` array of :func:`jaxgsa._core.bootstrap.ci_array`.

    Args:
        estimate: Point estimate the interval is centred on, for ``"gaussian"``.
        draws: Draws with the resample axis first. NaN draws are left out.
        conf_level: Two-sided confidence level.
        ci_method: Endpoint rule.

    Returns:
        Shape ``(2, *estimate.shape)``, in the dtype of ``draws``.
    """
    alpha = (1.0 - conf_level) / 2.0
    with np.errstate(all="ignore"):
        if ci_method == "gaussian":
            values, nan, count, mean = _nan_moments(draws)
            deviation = values - mean
            deviation[nan] = 0.0
            variance = (deviation**2).sum(axis=0) / np.where(count > 1, count - 1, np.nan)
            half = ndtri(1.0 - alpha) * np.sqrt(variance)
            ends = np.stack([estimate - half, estimate + half])
        else:
            ends = _quantiles(draws, np.array([alpha, 1.0 - alpha]))
        return ends.astype(draws.dtype)


# Columns that one thread orders at a time. They stay in the cache for 200 draws.
_QUANTILE_COLUMNS = 512


def _quantiles(draws: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Return ``np.nanquantile(draws, levels, axis=0)`` in float64, without its slow NaN path."""
    from jaxgsa._core.threads import run_tasks, worker_count  # noqa: PLC0415 (it uses this module)

    flat = draws.reshape(draws.shape[0], -1)
    step = _QUANTILE_COLUMNS
    blocks = [flat[:, start : start + step] for start in range(0, max(flat.shape[1], 1), step)]
    workers = worker_count(2 * blocks[0].nbytes, len(blocks))
    found = run_tasks(partial(_block_quantiles, levels=levels), blocks, workers)
    return np.concatenate(found, axis=1).reshape(len(levels), *draws.shape[1:])


def _block_quantiles(flat: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Return the quantiles of :func:`_quantiles` for one block of columns."""
    n = flat.shape[0]
    # A NaN sorts to the end, so the highest place shows whether a column has one.
    place = levels * (n - 1)
    low, high = np.floor(place).astype(int), np.ceil(place).astype(int)
    ordered = np.partition(flat, sorted({*low.tolist(), *high.tolist(), n - 1}), axis=0)
    if np.isnan(ordered[-1]).any():
        ordered = np.sort(flat, axis=0)
        count = n - np.isnan(ordered).sum(axis=0)
        place = levels[:, None] * np.maximum(count - 1, 0)
        low, high = np.floor(place).astype(int), np.ceil(place).astype(int)
        below, above = (np.take_along_axis(ordered, i, axis=0) for i in (low, high))
        weight = place - low
    else:
        below, above, weight = ordered[low], ordered[high], (place - low)[:, None]
    below, above = below.astype(np.float64), above.astype(np.float64)
    # Equal ends need no weights, and an infinite end times 0 would give NaN.
    with np.errstate(all="ignore"):  # a new thread does not have the state of the caller
        return np.where(below == above, below, below * (1.0 - weight) + above * weight)


def dropped_draws(draws: np.ndarray, *, pairs: bool = False) -> tuple[int, np.ndarray]:
    """Return :func:`jaxgsa._core.bootstrap.dropped_draws` of a NumPy array.

    Args:
        draws: Draws with the resample axis first.
        pairs: Whether the last two axes are a symmetric matrix, of which only the pairs
            ``j < k`` count.

    Returns:
        The number of dropped draws, and per resample whether it gave one.
    """
    nan = np.isnan(draws)
    if not nan.any():
        return 0, np.zeros(draws.shape[0], dtype=bool)
    dropped = nan & ~nan.all(axis=0)
    if pairs:
        dropped = np.triu(dropped, 1)
    return int(dropped.sum()), dropped.reshape(draws.shape[0], -1).any(axis=1)


_ROTATIONS = ((13, 15, 26, 6), (17, 29, 16, 24))


def _threefry_split(keys: np.ndarray, n: int) -> np.ndarray:
    """Return ``jax.random.split`` of threefry keys, computed in NumPy.

    XLA needs 50 to 110 ms to compile a split. The split itself is a few hundred additions.
    It is JAX's algorithm for ``jax_threefry_partitionable=True``: child ``i`` is the
    Threefry-2x32 hash, 20 rounds, of the counter ``(0, i)`` under the parent key (Salmon
    et al. 2011, "Parallel random numbers: as easy as 1, 2, 3").

    Args:
        keys: Key data, ``uint32``, shape ``(..., 2)``.
        n: Children per key.

    Returns:
        Key data of the children, shape ``(..., n, 2)``.
    """
    u32 = np.uint32
    first, second = keys[..., 0, None], keys[..., 1, None]
    schedule = (first, second, first ^ second ^ u32(0x1BD11BDA))
    x = np.zeros(n, dtype=u32) + first
    y = np.arange(n, dtype=u32) + second
    for step in range(5):
        for turn in _ROTATIONS[step % 2]:
            x = x + y
            y = ((y << u32(turn)) | (y >> u32(32 - turn))) ^ x
        x = x + schedule[(step + 1) % 3]
        y = y + schedule[(step + 2) % 3] + u32(step + 1)
    return np.stack([x, y], axis=-1)


def _threefry_child(first: int, second: int, count: int) -> tuple[int, int]:
    """Return child ``count`` of one threefry key, in Python integers."""
    mask = 0xFFFFFFFF
    schedule = (first, second, first ^ second ^ 0x1BD11BDA)
    x, y = first, (second + count) & mask
    for step in range(5):
        for turn in _ROTATIONS[step % 2]:
            x = (x + y) & mask
            y = (((y << turn) & mask) | (y >> (32 - turn))) ^ x
        x = (x + schedule[(step + 1) % 3]) & mask
        y = (y + schedule[(step + 2) % 3] + step + 1) & mask
    return x, y


def children(key: tuple[int, int], n: int) -> np.ndarray:
    """Return the ``n`` children of a threefry key, shape ``(n, 2)``."""
    return _threefry_split(np.array(key, dtype=np.uint32), n)


@lru_cache(maxsize=16)
def split_keys(key: tuple[int, int], n: int) -> np.ndarray:
    """Return the two children of each of the ``n`` children of a threefry key.

    Args:
        key: The two words of the key, from :func:`threefry_data`.
        n: Number of children.

    Returns:
        Key data, read-only, shape ``(n, 2, 2)``: child, grandchild, word.
    """
    found = _threefry_split(children(key, n), 2)
    found.flags.writeable = False
    return found


@lru_cache(maxsize=16)
def chain_keys(key: tuple[int, int], n: int) -> np.ndarray:
    """Return the two children of the keys of a chain of ``n`` splits.

    Each split makes two keys: the first is split next, the second is the key of the
    chain. The splits run in Python integers, because each needs the one before: about
    10 us per split.

    Args:
        key: The two words of the key, from :func:`threefry_data`.
        n: Number of splits.

    Returns:
        Key data, read-only, shape ``(n, 2, 2)``: split, child, word.
    """
    chain = []
    for _ in range(n):
        chain.append(_threefry_child(*key, 1))
        key = _threefry_child(*key, 0)
    found = _threefry_split(np.array(chain, dtype=np.uint32).reshape(n, 2), 2)
    found.flags.writeable = False
    return found


@lru_cache(maxsize=16)
def shuffle_keys(key: tuple[int, int], n: int, rounds: int) -> np.ndarray:
    """Return the keys that ``jax.random.permutation`` reads for ``n`` children of a key.

    Args:
        key: The two words of the key, from :func:`threefry_data`.
        n: Number of children, one per permutation.
        rounds: Sorts per permutation.

    Returns:
        Key data, read-only, shape ``(n, rounds, 2)``.
    """
    parents = children(key, n)
    found = np.empty((n, rounds, 2), dtype=np.uint32)
    for i in range(rounds):
        pair = _threefry_split(parents, 2)
        parents, found[:, i] = pair[:, 0], pair[:, 1]
    found.flags.writeable = False
    return found


def threefry_data(key: Array) -> tuple[int, int] | None:
    """Return the two words of a threefry key, or ``None`` if JAX has to split it."""
    if isinstance(key, Tracer) or not jax.config.jax_threefry_partitionable:
        return None
    if str(jax.random.key_impl(key)) != "threefry2x32":
        return None
    typed = jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key)
    first, second = np.asarray(jax.random.key_data(key) if typed else key).tolist()
    return first, second


def seed_key(seed: int) -> Array:
    """Return ``jax.random.key(seed)``. For an ordinary seed it compiles nothing."""
    ordinary = (
        0 <= seed < 2**31
        and jax.config.jax_default_prng_impl == "threefry2x32"
        and not jax.config.jax_random_seed_offset
    )
    if not ordinary:
        return jax.random.key(seed)
    words: Any = np.array([0, seed], dtype=np.uint32)
    return jax.random.wrap_key_data(words, impl="threefry2x32")
