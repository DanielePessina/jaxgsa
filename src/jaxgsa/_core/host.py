"""The steps around the kernels of the compiled engine, without JAX.

A call with ``engine="rust"`` compiles nothing in JAX: NumPy arrays go in, the loops
over samples, outputs and resamples run in that engine, and only the result holds JAX
arrays. Arguments named ``rust`` take the module of the engine. This module is the
Python side of the steps that all methods share. The JAX engine does not use it.

:class:`Columns` answers what the shared checks ask about an array.
:func:`kernel_outputs` and :func:`scaled_outputs` prepare the outputs for a kernel.
:func:`resolve_key`, :func:`on_sample` and :func:`over_resamples` choose the rows of
each estimate. :func:`interval` is :func:`jaxgsa._core.bootstrap.interval` on NumPy
draws.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property, partial
from types import ModuleType
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from jaxgsa._core import cpu
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.moments import scale_down
from jaxgsa._core.precision import x64_enabled
from jaxgsa._core.result import CIInfo
from jaxgsa._core.validation import YLayout, _layout_of, as_key, to_device


def host_array(a: Any) -> np.ndarray:
    """Return ``a`` as a NumPy array in C order, of the dtype that JAX would give it.

    Every step after this one can then read the array without a copy of its own.
    """
    a = cpu.native(np.asarray(a))
    return a.astype(jax.dtypes.canonicalize_dtype(a.dtype), order="C", copy=False)


def promote(Y: Any) -> tuple[np.ndarray, YLayout]:
    """Give outputs the missing axes of ``(N, T, K)``, without a copy, and name their layout."""
    return Y.reshape(Y.shape[0], *(1,) * (3 - Y.ndim), *Y.shape[1:]), _layout_of(Y)


def index_dtype(Y: np.ndarray, *wide: type[np.generic]) -> np.dtype[Any]:
    """Return the dtype of the indices of ``Y``, as the JAX kernels choose it.

    Args:
        Y: The outputs.
        *wide: The integer or boolean types whose indices have the default float
            type of JAX. For the others it is float32.
    """
    if any(np.issubdtype(Y.dtype, kind) for kind in wide):
        return np.dtype(jnp.result_type(float))
    return np.dtype(jnp.result_type(Y.dtype, jnp.float32))


def finite_rows(a: np.ndarray) -> npt.NDArray[np.bool_]:
    """Return which rows of ``a``, samples first, are finite."""
    flat = a.reshape(len(a), -1)
    # A row with a finite sum is finite. The other rows are rare, and their sum can overflow.
    with np.errstate(over="ignore", invalid="ignore"):
        ok = np.isfinite(flat.sum(axis=1))
    return ok if ok.all() else np.isfinite(flat).all(axis=1)


@dataclass(frozen=True)
class Columns:
    """The finite rows of an array, and the range and the variance of each column.

    Every number but ``ok`` has one value per column.

    Attributes:
        ok: Whether each row is finite.
        low: The lowest value, NaN for a column that holds NaN.
        high: The highest value, NaN for a column that holds NaN.
        largest: The largest finite size.
        spread: Function that reads the rows again and returns both variances.
    """

    ok: npt.NDArray[np.bool_]
    low: np.ndarray
    high: np.ndarray
    largest: np.ndarray
    spread: Callable[[], np.ndarray]

    @classmethod
    def of(cls, rust: ModuleType, a: Any) -> Columns:
        """Scan ``a``, samples first, with its other axes flattened."""
        rows = a.reshape(a.shape[0], -1)
        ok, (low, high, mean, nans, largest) = rust.scan(rows)
        low, high = (np.where(nans > 0, np.nan, v) for v in (low, high))
        return cls(ok, low, high, largest, partial(rust.spread, rows, mean))

    @cached_property
    def _variances(self) -> np.ndarray:
        return self.spread()

    @property
    def rounded_variance(self) -> np.ndarray:
        """The variance about the mean as rounded, which ``jnp.var`` computes."""
        return self._variances[0]

    @property
    def variance(self) -> np.ndarray:
        """The variance."""
        return self._variances[1]

    @cached_property
    def constant(self) -> npt.NDArray[np.bool_]:
        """Whether every value of a column is the same."""
        return self.low == self.high

    def zero_variance(self, *, centred: bool = False) -> npt.NDArray[np.bool_]:
        """Return the mask of ``_zero_variance_mask``: constant, or a variance that vanishes.

        Args:
            centred: Also test the variance about the exact mean, as ``rank`` does.
        """
        # JAX on a CPU takes a number below the smallest normal one for 0.
        tiny = np.finfo(self.low.dtype).tiny
        mask = self.constant | (self.rounded_variance < tiny)
        return mask | (self.variance < tiny) if centred else mask

    def power_of_two_scale(self) -> np.ndarray:
        """Return :func:`jaxgsa._core.moments.power_of_two_scale` of the columns."""
        info = np.finfo(self.low.dtype)
        with np.errstate(over="ignore", invalid="ignore"):
            spread = self.high - self.low
            half = self.high / 2 - self.low / 2
        use_half = np.isinf(spread) & np.isfinite(half)
        spread = np.where(use_half, half, np.where(np.isfinite(spread), spread, 0))
        exponent = np.frexp(spread)[1] + use_half
        exponent = np.clip(exponent, -(info.maxexp - 1), -info.minexp)
        return np.ldexp(np.ones_like(spread), -exponent)

    def overflow_scale(self) -> np.ndarray:
        """Return :func:`jaxgsa._core.moments.overflow_scale` of the columns."""
        return scale_down(np, self.largest)


def kernel_outputs(Y: np.ndarray, method: str) -> np.ndarray:
    """Return ``Y`` in a dtype that the kernels have. Integers become floats.

    A non-finite value needs no care here. The kernels make every index of
    its output NaN, as the JAX kernels do.

    Args:
        Y: Model outputs.
        method: Name of the calling method, for the message.

    Raises:
        ValueError: If the dtype is float16 or another that the kernels lack.
    """
    if not jnp.issubdtype(Y.dtype, jnp.inexact):
        Y = Y.astype(jnp.result_type(Y, float))
    if Y.dtype not in (np.float32, np.float64):
        raise ValueError(
            f"{method}: engine='rust' needs float32 or float64 outputs, got {Y.dtype}"
        )
    return Y


def scaled_outputs(
    Y: np.ndarray, columns: Columns, method: str, *, only_down: bool = False
) -> np.ndarray:
    """Return :func:`kernel_outputs` with each column times a power of 2.

    The spread of a column is then near 1, so its squares neither overflow nor
    vanish. For an index that does not depend on the scale of the output.

    Args:
        Y: Model outputs, samples first.
        columns: The scan of ``Y``.
        method: Name of the calling method, for the message.
        only_down: Leave columns with a small spread as they are.
    """
    values = kernel_outputs(Y, method)
    scale = columns.power_of_two_scale().reshape(Y.shape[1:])
    scale = np.minimum(scale, 1) if only_down else scale
    return values if (scale == 1).all() else values * scale.astype(values.dtype)


class _RustSeed(int):
    """A 64-bit seed that a compiled engine has already split from a key."""


def resolve_key(key: object, method: str, engine: str) -> Any:
    """Return what an engine draws from: a JAX key, or the seed of a compiled engine.

    ``k`` and ``jax.random.key(k)`` give the same seed.

    Args:
        key: The value the user passed as ``key=``. ``None`` stays ``None``.
        method: Method name for the error message, such as ``"pawn"``.
        engine: The value the user passed as ``engine=``.

    Raises:
        TypeError: As :func:`~jaxgsa._core.validation.as_key`.
        OverflowError: If an integer key is outside the signed 64-bit range,
            as :func:`jax.random.key`.
    """
    if isinstance(key, _RustSeed):
        return int(key)
    if (
        engine == "rust"
        and isinstance(key, int | np.integer)
        and not isinstance(key, bool | np.bool_)
    ):
        # Match jax.random.key: a Python int goes through int64, and without
        # x64 JAX keeps the low 32 bits of the seed in a two-word key.
        value = int(np.int64(key)) if isinstance(key, int) else int(key)
        bits = 64 if x64_enabled() else 32
        return value & (2**bits - 1)
    checked = as_key(key, method)
    if engine != "rust" or checked is None:
        return checked
    if jnp.issubdtype(checked.dtype, jax.dtypes.prng_key):
        checked = jax.random.key_data(checked)
    seed = 0
    # The default key has two words. A longer one folds the rest in with an odd factor.
    for i, word in enumerate(np.asarray(checked).ravel().tolist()):
        seed = (seed << 32 | word) if i < 2 else (seed * 0x9E3779B97F4A7C15 + word) & (2**64 - 1)
    return seed


def on_sample(kernel: Callable[[np.ndarray], Any], n: int) -> Any:
    """Return what a kernel of :func:`over_resamples` gives for the sample of ``n`` rows itself."""
    found = kernel(np.arange(n, dtype=np.int32)[None])
    return tuple(a[0] for a in found) if isinstance(found, tuple) else found[0]


def over_resamples(
    rust: ModuleType,
    seed: int,
    count: int,
    n: int,
    kernel: Callable[[np.ndarray], Any],
    *,
    keep: int | None = None,
    shuffled: bool = False,
) -> Any:
    """Draw the rows of every resample and run a kernel on them, block by block.

    The rows of one block use at most a quarter of the memory budget. The
    result does not depend on the block size.

    Args:
        rust: The engine.
        seed: Seed of the draws.
        count: Number of resamples.
        n: Number of rows of the sample.
        kernel: Function of the rows ``(r, keep)`` of some resamples that
            returns their results, an array or a tuple of arrays, resamples first.
        keep: Rows of a resample, or ``None`` for ``n``.
        shuffled: Draw without replacement.

    Returns:
        The results of all resamples.
    """
    block = int(max(1, min(count, get_memory_budget() / 4 / (4 * n))))
    parts = [
        kernel(
            rust.draw_rows(seed, min(block, count - at), n, first=at, keep=keep, shuffled=shuffled)
        )
        for at in range(0, count, block)
    ]
    if len(parts) == 1:
        return parts[0]
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate(field) for field in zip(*parts, strict=True))
    return np.concatenate(parts)


def interval(
    rust: ModuleType,
    points: Mapping[str, np.ndarray],
    draws: Mapping[str, np.ndarray],
    *,
    level: float,
    method: Literal["quantile", "gaussian"],
    n_bootstrap: int,
    keep_replicates: bool,
    shift_draws: bool = False,
) -> tuple[dict[str, np.ndarray], CIInfo]:
    """Do the work of :func:`jaxgsa._core.bootstrap.interval` on NumPy arrays."""
    conf = {}
    for name, point in points.items():
        used = draws[name]
        if shift_draws and method == "quantile":
            used = used - (mean_of_draws(rust, used) - np.asarray(point))
        flat = used.reshape(n_bootstrap, -1)
        ends, _, _ = rust.intervals(flat, level=level, normal=method == "gaussian")
        ends = ends.reshape(2, *point.shape)
        if method == "gaussian":
            half = ends[0] * ends.dtype.type(ndtri(1 - (1 - level) / 2))
            ends = np.stack([point - half, point + half])
        conf[name] = ends.astype(draws[name].dtype, copy=False)
    kept = {name: to_device(value) for name, value in draws.items()} if keep_replicates else None
    return conf, CIInfo(level=level, method=method, n_bootstrap=n_bootstrap, replicates=kept)


def mean_of_draws(rust: ModuleType, draws: np.ndarray) -> np.ndarray:
    """Return the mean over the resamples, the first axis, without the NaN draws."""
    flat = draws.reshape(draws.shape[0], -1)
    return rust.intervals(flat, level=0.5, normal=True)[1].reshape(draws.shape[1:])
