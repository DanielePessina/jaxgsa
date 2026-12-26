"""Adapter: the Sobol kernels of ``analyze`` in a compiled engine.

:func:`analyze_no_bootstrap` and :func:`analyze_bootstrap` replace
``_analyze_no_bootstrap`` and ``_analyze_bootstrap`` for a compiled engine.
They take the same arguments, return the same ``SobolResult`` and give the
same warnings. :func:`output_variance` gives the variance of the result. The
input checks run in the engine too (see :mod:`jaxgsa._core.host`), so a call compiles
nothing in JAX.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Literal

import numpy as np
from jax import Array

from jaxgsa._core.bootstrap import CIInfo, warn_dropped_draws
from jaxgsa._core.host import Columns, kernel_outputs, scaled_outputs
from jaxgsa._core.invalid import InvalidReport
from jaxgsa._core.validation import to_device
from jaxgsa.sobol import _analyze as host
from jaxgsa.sobol._estimators import check_exact_count
from jaxgsa.sobol._result import SobolResult
from jaxgsa.sobol._sampling import SobolSamples

_METHOD = "jaxgsa.sobol.analyze"


def unsupported_reason(
    *,
    estimator: str,
    n_bootstrap: int,
    ci_method: str,
    keep_replicates: bool,
    slice_chunk_size: int | None,
) -> str | None:
    """Return the setting the compiled kernels cannot honour, or ``None``."""
    if estimator != "saltelli-jansen":
        return f"estimator={estimator!r}; it has 'saltelli-jansen' only"
    if n_bootstrap > 0 and ci_method != "quantile":
        return f"ci_method={ci_method!r}; it has 'quantile' only"
    if keep_replicates:
        return "keep_replicates=True; it reduces the draws to intervals inside the kernel"
    if slice_chunk_size is not None:
        return "slice_chunk_size; it has no slice batches"
    return None


def _shape_like(x: np.ndarray, Y: np.ndarray, lead: int, trail: int) -> Array:
    """Reshape ``(*lead, slices, *trail)`` so the slice axis is that of ``Y``."""
    return to_device(x.reshape(*x.shape[:lead], *Y.shape[1:], *x.shape[x.ndim - trail :]))


def _point_fields(blood: ModuleType, Y: np.ndarray, D: int, second: bool) -> dict[str, Any]:
    """Compute the point estimates as ``SobolResult`` fields."""
    S1, ST, S2 = blood.point(Y, D, second=second)
    return {
        "S1": _shape_like(S1.T, Y, 0, 1),
        "ST": _shape_like(ST.T, Y, 0, 1),
        "S2": None if S2 is None else _shape_like(np.moveaxis(S2, -1, 0), Y, 0, 2),
    }


def output_variance(blood: ModuleType, Y: Any, columns: Columns) -> np.ndarray:
    """Return the variance of each output over the design, also where the squares overflow."""
    variance = columns.variance
    if np.isinf(variance).any():
        scale = columns.overflow_scale()
        scaled = kernel_outputs(Y, _METHOD, blood.ENGINE).reshape(Y.shape[0], -1) * scale
        with np.errstate(over="ignore"):
            variance = Columns.of(blood, scaled).variance / scale / scale
    # ``jnp.var`` gives float32 for the integers of up to 32 bits.
    narrow = Y.dtype.kind in "iub" and Y.dtype.itemsize < 8
    return variance.reshape(Y.shape[1:]).astype(np.float32 if narrow else variance.dtype)


def analyze_no_bootstrap(
    samples: SobolSamples,
    Y: np.ndarray,
    *,
    slice_chunk_size: int | None,
    estimator: str,
    invalid: InvalidReport,
    blood: ModuleType,
    columns: Columns,
    expand_map: Array | None = None,
) -> SobolResult:
    """Do the work of ``_analyze_no_bootstrap`` with the compiled kernels."""
    del slice_chunk_size  # rejected by unsupported_reason
    del expand_map  # the preamble expands a NumPy array itself
    values = scaled_outputs(Y, columns, _METHOD, blood.ENGINE, only_down=True)
    fields = _point_fields(blood, values, samples.n_params, samples.calc_second_order)
    return SobolResult(
        **fields,
        problem=samples.problem,
        invalid=invalid,
        estimator=estimator,
        engine=blood.ENGINE,
    )


def analyze_bootstrap(
    samples: SobolSamples,
    Y: np.ndarray,
    *,
    estimator: str,
    n_bootstrap: int,
    conf_level: float,
    ci_method: Literal["quantile", "gaussian"],
    key: int,
    slice_chunk_size: int | None,
    invalid: InvalidReport,
    keep_replicates: bool,
    check_near_constant: bool,
    blood: ModuleType,
    columns: Columns,
) -> tuple[SobolResult, str | None]:
    """Do the work of ``_analyze_bootstrap`` with the compiled kernels.

    The kernels have their own random generator, seeded from ``key``. The same
    key gives the same draws on every call, but not the draws of the JAX
    engine.
    """
    del slice_chunk_size, keep_replicates  # rejected by unsupported_reason
    D, second = samples.n_params, samples.calc_second_order
    values = scaled_outputs(Y, columns, _METHOD, blood.ENGINE, only_down=True)
    check_exact_count(Y.shape[0] // host._saltelli_step(D, second), values.dtype)
    fields = _point_fields(blood, values, D, second)
    ends, (dropped, hit, near) = blood.bootstrap(
        values,
        D,
        second=second,
        n_bootstrap=n_bootstrap,
        seed=key,
        level=conf_level,
        with_stats=True,
    )
    names = ("S1", "ST", "S2") if second else ("S1", "ST")
    warn_dropped_draws(
        _METHOD,
        {name: int(count) for name, count in zip(names, dropped, strict=False)},
        int(hit.sum()),
        n_bootstrap,
        cause=host._DROPPED_DRAW_CAUSE,
    )
    large_draws = None
    if check_near_constant:
        large_draws = host._large_draws_sentence(near.astype(np.int64), n_bootstrap, ci_method)

    ends = ends.transpose(2, 1, 0)  # (lower/upper, slices, indices)
    fields["S1_conf"] = _shape_like(ends[..., :D], values, 1, 1)
    fields["ST_conf"] = _shape_like(ends[..., D : 2 * D], values, 1, 1)
    if second:
        # The kernel returns each pair j < k once. The diagonal is NaN.
        S2_conf = np.full((*ends.shape[:2], D, D), np.nan, ends.dtype)
        j, k = np.triu_indices(D, 1)
        S2_conf[..., j, k] = S2_conf[..., k, j] = ends[..., 2 * D :]
        fields["S2_conf"] = _shape_like(S2_conf, values, 1, 2)
    result = SobolResult(
        **fields,
        ci=CIInfo(level=conf_level, method=ci_method, n_bootstrap=n_bootstrap, replicates=None),
        problem=samples.problem,
        invalid=invalid,
        estimator=estimator,
        engine=blood.ENGINE,
    )
    return result, large_draws
