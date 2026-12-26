"""Shared input transforms for expansion methods (HDMR, PCE)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import ndtr
from scipy import special

from jaxgsa._core import cpu
from jaxgsa._core.precision import unit_clip_bounds
from jaxgsa._core.sampling import UNIT_CLIP
from jaxgsa.problem import (
    _CONTINUOUS_FAMILY_SPECS,
    CategoricalSpec,
    ContinuousFamilySpec,
    Problem,
    UniformSpec,
)


def _truncnorm_cdf(
    z: Array, a: float | np.ndarray, b: float | np.ndarray, *, clip: bool = True
) -> Array:
    """CDF of a standard normal truncated to ``[a, b]``, evaluated at ``z``.

    This exists so the transform stays on device: ``scipy.stats.truncnorm.cdf``
    needs a host read of the array, which raises ``TracerArrayConversionError``
    under ``jit``, ``vmap``, or ``jacrev``.

    The definition is ``(Phi(z) - Phi(a)) / (Phi(b) - Phi(a))``. Written that
    way it cancels catastrophically when ``a`` and ``b``
    both sit far out in the *upper* tail, because ``Phi`` of both is within
    rounding of 1 and the difference is all round-off. The standard remedy,
    which scipy also uses, is to work with the survival function there:
    ``Phi(-x)`` keeps the same values small and well separated, and

        (Phi(-a) - Phi(-z)) / (Phi(-a) - Phi(-b))

    is the same quantity with no cancellation. The lower tail needs no such
    care, since the direct form is already well conditioned there.

    ``a`` and ``b`` are Python floats read off the spec, so the branch between
    the two forms is taken at trace time and never depends on data. They may
    also be host arrays of per-column bounds, broadcast against ``z``; the
    caller then guarantees that every ``a`` falls on the same side of 0, so
    one branch serves all columns.

    Args:
        z: Standardised values, any shape.
        a: Lower truncation bound in standard units. May be ``-inf``. A host
            array holds one bound per column of ``z``.
        b: Upper truncation bound in standard units. May be ``+inf``. A host
            array holds one bound per column of ``z``.
        clip: Clamp the result to ``[0, 1]`` when ``True`` (the default). A
            ``z`` outside ``[a, b]`` otherwise computes to a value outside
            ``[0, 1]``, which is what :func:`cdf_to_unit_interval` needs to
            tell an out-of-declared-support sample from an in-range one; pass
            ``False`` there.

    Returns:
        Values in ``[0, 1]`` when ``clip`` is ``True``, the same shape as
        ``z``. Otherwise a value outside ``[0, 1]`` marks ``z`` outside
        ``[a, b]``.
    """
    # Cast the bounds to z's dtype: ndtr rejects integer inputs, and matching
    # the dtype keeps the whole expression in the caller's precision instead
    # of silently promoting a float32 column to float64 under x64.
    lo = jnp.asarray(a, dtype=z.dtype)
    hi = jnp.asarray(b, dtype=z.dtype)
    if bool(np.all(np.asarray(a) > 0.0)):  # interval in the upper tail: use the survival function
        sf_a, sf_b = ndtr(-lo), ndtr(-hi)
        u = (sf_a - ndtr(-z)) / (sf_a - sf_b)
    else:
        cdf_a, cdf_b = ndtr(lo), ndtr(hi)
        u = (ndtr(z) - cdf_a) / (cdf_b - cdf_a)
    return jnp.clip(u, 0.0, 1.0) if clip else u


def _uniform_to_unit(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map values on ``[low, high]`` to ``[0, 1]`` with the arithmetic XLA uses.

    XLA divides by the width as multiplication by its reciprocal. Doing the
    same on the host keeps the NumPy and JAX paths bit-identical in float32
    and float64, where a division can differ in the last bit.

    Args:
        x: The column to map, float dtype.
        low: Lower bound.
        high: Upper bound.

    Returns:
        The mapped column in the dtype of ``x``.
    """
    dtype = x.dtype
    return (x - dtype.type(low)) * (dtype.type(1) / dtype.type(high - low))


def host_unit_interval(X: np.ndarray, specs: Sequence[Any]) -> np.ndarray:
    """Do the work of :func:`cdf_to_unit_interval` with NumPy and SciPy.

    SciPy computes the CDFs in float64. The result has the dtype of ``X``, or
    the default float dtype for integers.

    Args:
        X: ``(N, D)`` input samples in physical units.
        specs: The marginal of each column, none of them categorical.

    Returns:
        ``(N, D)`` array with the values that :func:`cdf_to_unit_interval` gives,
        the ones outside ``[0, 1]`` included.
    """
    if not np.issubdtype(X.dtype, np.floating):
        X = X.astype(jnp.result_type(X.dtype, float))
    clip_lo, clip_hi = unit_clip_bounds(UNIT_CLIP, X.dtype)
    out = np.empty_like(X)
    for d, spec in enumerate(specs):
        x = X[:, d]
        if isinstance(spec, UniformSpec):
            out[:, d] = _uniform_to_unit(x, spec.low, spec.high)
            continue
        if isinstance(spec, _CONTINUOUS_FAMILY_SPECS):
            low, high = spec.support()
            u = spec.cdf(x)
            # The signal for a value outside the support, as in the specs' jax_cdf.
            outside = (x - low) / (high - low) if np.isfinite(high) else x
            u = np.where((x < low) | (x > high) | np.isnan(x), outside, u)
        else:
            std = math.sqrt(spec.variance)
            z = (x.astype(np.float64) - spec.mean) / std
            a = -np.inf if spec.low is None else (spec.low - spec.mean) / std
            b = np.inf if spec.high is None else (spec.high - spec.mean) / std
            if a > 0:  # in the upper tail, the survival function keeps the digits
                z, a, b = -z, -b, -a
                u = (special.ndtr(b) - special.ndtr(z)) / (special.ndtr(b) - special.ndtr(a))
            else:
                u = (special.ndtr(z) - special.ndtr(a)) / (special.ndtr(b) - special.ndtr(a))
        u = u.astype(X.dtype)
        out[:, d] = np.where((u >= 0) & (u <= 1), np.clip(u, clip_lo, clip_hi), u)
    return out


def cdf_to_unit_interval(X: Array, problem: Problem) -> Array:
    """Map each column of ``X`` to ``[0, 1]`` through its marginal CDF.

    Uniform inputs use an affine map. Gaussian inputs, truncated or not, go
    through their normal CDF. The other continuous families go through their
    own CDF. The result suits a B-spline basis directly, or
    a further affine map to ``[-1, 1]`` for Legendre polynomials.

    The two families do not treat the interval ends the same way, and the
    difference is deliberate.

    * A Gaussian column is clipped to ``[UNIT_CLIP, 1 - UNIT_CLIP]``, with the
      upper bound brought inside the column's own dtype — but only when the
      raw CDF value already lies in ``[0, 1]``. The normal CDF saturates to
      exactly 0 or 1 in the far tails at float precision, and the clip keeps
      those in-range samples off the ends. A *truncated* Gaussian sample
      outside its declared ``[low, high]`` computes a value outside ``[0, 1]``
      instead (see :func:`_truncnorm_cdf`), and that value is left alone, for
      the same reason a uniform column is (next bullet).
    * A uniform column is not clipped. The affine map is exact, so a sample
      inside the declared bounds already lands in ``[0, 1]``, and 0 and 1 are
      legitimate values for a sample that sits on a bound. A sample *outside*
      the declared bounds maps outside ``[0, 1]``, and it must stay there:
      :func:`jaxgsa.pawn._analyze._equal_width_bins` reads that as its
      out-of-range signal and drops the sample. Clipping the column would
      hide the caller's mistake instead.
    * A lognormal, Weibull, triangular or beta column goes through its own
      CDF (the spec's ``jax_cdf``) and is treated like a
      Gaussian one: in-range values are clipped off 0 and 1, and a sample
      outside the support maps outside ``[0, 1]`` and is left alone.

    Args:
        X: ``(N, D)`` input samples in physical units.
        problem: Problem with per-dimension distribution specs.

    Returns:
        ``(N, D)`` array. Every column lies in ``[0, 1]`` for every sample
        within its declared support. A sample outside the declared support
        of a uniform or truncated Gaussian marginal maps outside ``[0, 1]``,
        which is the out-of-range signal the callers read.

    Raises:
        ValueError: If any parameter is categorical. Its step CDF collapses
            each level onto one point, which would silently discard the level
            structure. The expansion methods that call this transform already
            reject categorical problems up front, so this is a second,
            layered guard.
    """
    X = cpu.native(X)
    if problem.n_params < GROUPED_MIN_D:
        return _cdf_by_column(X, problem)
    return _cdf_by_group(X, problem)


# Smallest D that takes the grouped transform. Below it the per-column loop is
# cheap, and it keeps float32 results bit-identical to earlier releases: under
# `jit` XLA fuses the grouped form differently, and its fused multiply-add
# contraction then moves float32 values in the last bit. The loop dispatches
# eagerly per column, so it costs seconds at D in the hundreds; the grouped
# form costs a fraction of a second.
GROUPED_MIN_D = 17


def _cdf_by_column(X: Array, problem: Problem) -> Array:
    """Map each column through its marginal CDF, one column at a time.

    Args:
        X: ``(N, D)`` input samples in physical units.
        problem: Problem with per-dimension distribution specs.

    Returns:
        ``(N, D)`` array. See :func:`cdf_to_unit_interval`.

    Raises:
        ValueError: If any parameter is categorical.
    """
    from jax.scipy.stats import norm as jax_norm

    D = problem.n_params
    cols = []  # one column per dimension, stacked at the end into (N, D)
    host = cpu.view(X)
    # Only for float data: NumPy would cut the bounds to the type of an integer X.
    float_host = host if host is not None and host.dtype.kind == "f" else None

    # CDF-to-unit-interval mapping: apply F(x) per dimension. For Gaussian
    # inputs, standardised truncation bounds a=(lo-mu)/sigma, b=(hi-mu)/sigma
    # follow scipy's truncnorm convention. Only the Gaussian branches clip; see
    # the docstring for why the uniform branch must not.
    for d in range(D):
        spec = problem.input_specs[d]
        if isinstance(spec, CategoricalSpec):
            raise ValueError(
                f"Parameter {problem.names[d]!r} is categorical; its step CDF is "
                "many-to-one and has no meaningful unit-interval image. Use "
                "jaxgsa.optimal_transport, jaxgsa.borgonovo, or jaxgsa.sobol "
                "for categorical inputs"
            )
        if isinstance(spec, UniformSpec):  # affine map (x - lo)/(hi - lo) is the CDF of U(lo, hi)
            if (
                float_host is not None
                and isinstance(spec.low, float)
                and isinstance(spec.high, float)
            ):
                # The digits of the line below, without a program for each step.
                cols.append(_uniform_to_unit(float_host[:, d], spec.low, spec.high))
            else:
                cols.append((X[:, d] - spec.low) / (spec.high - spec.low))
            continue
        if isinstance(spec, _CONTINUOUS_FAMILY_SPECS):
            cols.append(family_cdf_block(X[:, d : d + 1], [spec])[:, 0])
            continue
        # math.sqrt, not float(jnp.sqrt(...)): inside a trace jnp.sqrt returns a
        # tracer even for a Python-float input, so float() on it raises. The
        # variance is a plain float on the spec, so no JAX op is needed at all,
        # and this keeps the whole branch below concrete at trace time.
        std = math.sqrt(spec.variance)
        if spec.low is not None or spec.high is not None:
            a = -np.inf if spec.low is None else (spec.low - spec.mean) / std
            b = np.inf if spec.high is None else (spec.high - spec.mean) / std
            # clip=False: an out-of-declared-bounds sample must compute to a
            # value outside [0, 1], not be silently folded into the nearest
            # edge bin. See the docstring above and _truncnorm_cdf.
            u = _truncnorm_cdf((X[:, d] - spec.mean) / std, a, b, clip=False)
        else:  # unbounded Gaussian -- stays on device via jax.scipy
            u = jax_norm.cdf(X[:, d], loc=spec.mean, scale=std)
        # The upper bound is pulled in to the last float below 1.0 when the
        # dtype cannot tell 1 - UNIT_CLIP from 1. The lower bound is left at
        # UNIT_CLIP, which float32 represents exactly; widening it for
        # symmetry would discard information and move numbers for nothing.
        # See unit_clip_bounds. Only applied to values already in [0, 1]: a
        # truncated sample outside its declared bounds must stay outside.
        clip_lo, clip_hi = unit_clip_bounds(UNIT_CLIP, u.dtype)
        in_range = (u >= 0.0) & (u <= 1.0)
        cols.append(jnp.where(in_range, jnp.clip(u, clip_lo, clip_hi), u))

    if host is None:
        return jnp.column_stack(cols)
    parts = [cpu.readable(c)[:, None] for c in cols]
    return cpu.put(cpu.concatenate(parts, axis=1), like=X)


def _cdf_by_group(X: Array, problem: Problem) -> Array:
    """Map the columns through their marginal CDFs, one op per marginal family.

    Args:
        X: ``(N, D)`` input samples in physical units.
        problem: Problem with per-dimension distribution specs.

    Returns:
        ``(N, D)`` array. See :func:`cdf_to_unit_interval`.

    Raises:
        ValueError: If any parameter is categorical.
    """
    D = problem.n_params
    X = jnp.asarray(X)
    dtype = X.dtype if jnp.issubdtype(X.dtype, jnp.floating) else jnp.result_type(X.dtype, float)
    X = X.astype(dtype)

    # CDF-to-unit-interval mapping: apply F(x) per dimension. For Gaussian
    # inputs, standardised truncation bounds a=(lo-mu)/sigma, b=(hi-mu)/sigma
    # follow scipy's truncnorm convention. Only the Gaussian branches clip; see
    # the docstring for why the uniform branch must not.
    #
    # Columns are grouped by marginal family and each group goes through one
    # broadcast op, so the number of eager dispatches does not grow with D. The
    # per-column constants are computed on the host in double precision and
    # cast to the column dtype, which is exactly what a Python-float operand
    # becomes inside a single-column op. Run eagerly, the result is bit-identical to a
    # column-by-column loop.
    uniform: list[int] = []
    plain: list[int] = []  # unbounded Gaussian
    lower: list[int] = []  # truncated, interval not in the upper tail
    upper: list[int] = []  # truncated, interval in the upper tail
    consts: dict[int, tuple[float, ...]] = {}
    # lognormal, Weibull, triangular, beta columns, grouped by family
    families: dict[str, list[tuple[int, ContinuousFamilySpec]]] = {}
    for d in range(D):
        spec = problem.input_specs[d]
        if isinstance(spec, CategoricalSpec):
            raise ValueError(
                f"Parameter {problem.names[d]!r} is categorical; its step CDF is "
                "many-to-one and has no meaningful unit-interval image. Use "
                "jaxgsa.optimal_transport, jaxgsa.borgonovo, or jaxgsa.sobol "
                "for categorical inputs"
            )
        if isinstance(spec, UniformSpec):  # affine map (x - lo)/(hi - lo) is the CDF of U(lo, hi)
            uniform.append(d)
            consts[d] = (spec.low, spec.high - spec.low)
            continue
        if isinstance(spec, _CONTINUOUS_FAMILY_SPECS):
            families.setdefault(spec.dist, []).append((d, spec))
            continue
        # math.sqrt, not float(jnp.sqrt(...)): inside a trace jnp.sqrt returns a
        # tracer even for a Python-float input, so float() on it raises. The
        # variance is a plain float on the spec, so no JAX op is needed at all,
        # and this keeps the whole branch below concrete at trace time.
        std = math.sqrt(spec.variance)
        if spec.low is not None or spec.high is not None:
            a = -np.inf if spec.low is None else (spec.low - spec.mean) / std
            b = np.inf if spec.high is None else (spec.high - spec.mean) / std
            (upper if a > 0.0 else lower).append(d)
            consts[d] = (spec.mean, std, a, b)
        else:
            plain.append(d)
            consts[d] = (spec.mean, std)

    def column_consts(group: list[int], n: int) -> list[Array]:
        values = np.asarray([consts[d][:n] for d in group], dtype=np.float64)
        return [jnp.asarray(values[:, j], dtype=dtype) for j in range(n)]

    # The upper bound is pulled in to the last float below 1.0 when the
    # dtype cannot tell 1 - UNIT_CLIP from 1. The lower bound is left at
    # UNIT_CLIP, which float32 represents exactly; widening it for
    # symmetry would discard information and move numbers for nothing.
    # See unit_clip_bounds. Only applied to values already in [0, 1]: a
    # truncated sample outside its declared bounds must stay outside.
    clip_lo, clip_hi = unit_clip_bounds(UNIT_CLIP, dtype)

    def clipped(u: Array) -> Array:
        in_range = (u >= 0.0) & (u <= 1.0)
        return jnp.where(in_range, jnp.clip(u, clip_lo, clip_hi), u)

    parts: list[tuple[list[int], Array]] = []
    if uniform:
        low, width = column_consts(uniform, 2)
        parts.append((uniform, (X[:, uniform] - low) / width))
    if plain:
        mean, std = column_consts(plain, 2)
        parts.append((plain, clipped(ndtr((X[:, plain] - mean) / std))))
    for group in (lower, upper):
        if group:
            mean, std = column_consts(group, 2)
            a_host = np.asarray([consts[d][2] for d in group], dtype=np.float64)
            b_host = np.asarray([consts[d][3] for d in group], dtype=np.float64)
            # clip=False: an out-of-declared-bounds sample must compute to a
            # value outside [0, 1], not be silently folded into the nearest
            # edge bin. See the docstring above and _truncnorm_cdf.
            u = _truncnorm_cdf((X[:, group] - mean) / std, a_host, b_host, clip=False)
            parts.append((group, clipped(u)))
    for members in families.values():
        group = [d for d, _ in members]
        parts.append((group, family_cdf_block(X[:, group], [spec for _, spec in members])))
    return _in_column_order(parts, D)


def _stacked_params(specs: list[ContinuousFamilySpec], dtype: Any) -> tuple[Array, ...]:
    """Stack the parameters of same-family specs into per-column arrays.

    The values are gathered in float64 on the host and cast to ``dtype``,
    which is what a Python-float operand becomes inside a single-column op.

    Args:
        specs: Specs of one family, one per column.
        dtype: Target dtype of the columns.

    Returns:
        One array of shape ``(len(specs),)`` per family parameter.
    """
    values = np.asarray([spec.params() for spec in specs], dtype=np.float64)
    return tuple(jnp.asarray(values[:, j], dtype=dtype) for j in range(values.shape[1]))


def family_cdf_block(X_block: Array, specs: list[ContinuousFamilySpec]) -> Array:
    """Map columns of one lognormal, Weibull, triangular or beta family to ``[0, 1]``.

    In-range values are clipped off 0 and 1 the same way a Gaussian column
    is. A value outside the declared support maps outside ``[0, 1]`` and is
    left alone, the out-of-range signal a uniform column also gives.

    Args:
        X_block: ``(N, k)`` physical values, one column per spec.
        specs: ``k`` specs of the same family.

    Returns:
        ``(N, k)`` array of CDF values.
    """
    X_block = jnp.asarray(X_block)
    dtype = (
        X_block.dtype
        if jnp.issubdtype(X_block.dtype, jnp.floating)
        else jnp.result_type(X_block.dtype, float)
    )
    X_block = X_block.astype(dtype)
    u = type(specs[0]).jax_cdf(X_block, _stacked_params(specs, dtype))
    clip_lo, clip_hi = unit_clip_bounds(UNIT_CLIP, dtype)
    in_range = (u >= 0.0) & (u <= 1.0)
    return jnp.where(in_range, jnp.clip(u, clip_lo, clip_hi), u)


def _in_column_order(parts: list[tuple[list[int], Array]], D: int) -> Array:
    """Stack per-group column blocks and restore the original column order.

    Args:
        parts: ``(column_indices, block)`` pairs, where ``block`` has shape
            ``(N, len(column_indices))``. Together the indices cover
            ``range(D)`` exactly once.
        D: Total number of columns.

    Returns:
        Array of shape ``(N, D)`` whose column ``d`` is the block column that
        was labelled ``d``.
    """
    if len(parts) == 1 and parts[0][0] == list(range(D)):
        return parts[0][1]
    labels = np.concatenate([np.asarray(idx, dtype=np.int64) for idx, _ in parts])
    stacked = jnp.concatenate([block for _, block in parts], axis=1)
    return stacked[:, jnp.asarray(np.argsort(labels))]
