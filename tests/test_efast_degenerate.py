"""eFAST per-curve zero-variance warning: it names exactly the NaN entries.

The kernel gives a search curve NaN ``S1`` and ``ST`` when the curve is
constant (``max == min``) or when its power spectrum is 0 in the working
dtype (the CPU flushes values below the smallest normal float). The
per-curve warning used ``var == 0`` instead. A constant curve of 0.1 or 0.3
has a variance of about 1e-33 (float64) or 1e-15 (float32), not 0, so its
indices were NaN with no warning. A slice whose every curve is constant, at
different values, varies as a whole: the slice warning does not fire, and
the per-curve warning left it out too. The kernel now returns its own flag,
and the warning counts it.
"""

from __future__ import annotations

import os
import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import JaxgsaWarning, efast
from jaxgsa.efast import EFASTResult
from jaxgsa.efast._sampling import _frequency_plan
from jaxgsa.problem import Problem

D = 3
N = 256
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
CURVE_WARNING = re.compile(r"jaxgsa\.efast: (\d+) search-curve/output slice\(s\) have zero")
_THIS_FILE = os.path.abspath(__file__)


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _design() -> tuple[efast.EFASTSamples, np.ndarray, np.ndarray]:
    """The ticket's design: 256 per curve, ``f = sin(2 pi x1) + 2 x2^2 + x1 x2``."""
    design = efast.sample(UNIT, N, seed=0, verbose=False)
    X = np.asarray(design.samples, dtype=np.float64)
    f = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 1]
    return design, X, f


def _analyze(design, Y, **kwargs) -> tuple[EFASTResult, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = efast.analyze(design, Y, verbose=False, **kwargs)
    assert isinstance(result, EFASTResult)
    return result, [w for w in caught if issubclass(w.category, JaxgsaWarning)]


def _curve_counts(caught: list[warnings.WarningMessage]) -> list[int]:
    """The integer counts of the per-curve warnings, one per warning."""
    return [int(m.group(1)) for w in caught if (m := CURVE_WARNING.match(str(w.message)))]


def _nan_flags(result: EFASTResult) -> np.ndarray:
    S1, ST = np.asarray(result.S1), np.asarray(result.ST)
    assert np.array_equal(np.isnan(S1), np.isnan(ST))
    return np.isnan(S1)


@X64
@pytest.mark.parametrize("c", [0.0, 0.1, 0.3])
def test_constant_curve_warns_once_and_is_nan(x64, c):
    """The reproduction: x1's search curve set to ``c``."""
    design, _, f = _design()
    y = f.copy()
    y[:N] = c
    with jax.enable_x64(x64):
        result, caught = _analyze(design, jnp.asarray(y.astype(_dtype(x64))))
    assert _curve_counts(caught) == [1]
    assert len(caught) == 1
    assert caught[0].filename == _THIS_FILE
    assert np.array_equal(_nan_flags(result), [True, False, False])


@X64
def test_multi_output_names_each_constant_curve(x64):
    """``(n_runs, T, K)`` with constant curves in some slices only."""
    design, X, f = _design()
    Y = np.stack([np.stack([f, 2.0 * f + X[:, 2]], axis=-1)] * 2, axis=1)  # (n, 2, 2)
    Y[:N, 0, 1] = 0.1  # curve 0 of slice (0, 1)
    Y[N : 2 * N, 1, 0] = 0.3  # curve 1 of slice (1, 0)
    Y[2 * N :, 1, 0] = 0.7  # curve 2 of slice (1, 0)
    expected = np.zeros((2, 2, D), dtype=bool)
    expected[0, 1, 0] = expected[1, 0, 1] = expected[1, 0, 2] = True
    with jax.enable_x64(x64):
        for chunk in (None, 1):
            result, caught = _analyze(
                design, jnp.asarray(Y.astype(_dtype(x64))), slice_chunk_size=chunk
            )
            assert _curve_counts(caught) == [3]
            assert len(caught) == 1
            assert np.array_equal(_nan_flags(result), expected)


@X64
def test_every_curve_constant_at_different_values_warns(x64):
    """The slice varies, so the slice warning is silent; the curves are named."""
    design, _, _ = _design()
    y = np.repeat([0.1, 0.2, 0.3], N)
    with jax.enable_x64(x64):
        result, caught = _analyze(design, jnp.asarray(y.astype(_dtype(x64))))
    assert _curve_counts(caught) == [3]
    assert len(caught) == 1
    assert np.array_equal(_nan_flags(result), [True, True, True])


@X64
def test_constant_slice_gets_only_the_slice_warning(x64):
    """A slice constant on every curve, at one value: the slice warning covers it."""
    design, _, f = _design()
    Y = np.stack([f, np.full(D * N, 0.1)], axis=-1)
    with jax.enable_x64(x64):
        result, caught = _analyze(design, jnp.asarray(Y.astype(_dtype(x64))))
    assert _curve_counts(caught) == []
    assert len(caught) == 1
    assert "1/2 output(s) have zero variance" in str(caught[0].message)
    assert np.array_equal(_nan_flags(result), [[False] * D, [True] * D])


@X64
def test_underflowing_curve_is_counted(x64):
    """Curve 0 is ``s * (1 + x2)``, for scales near the smallest normal float.

    In a band of scales the curve's variance is a normal float, so
    ``var == 0`` is false, but every power term of its spectrum flushes to 0
    and the kernel gives NaN. The warning reads the kernel's flag, so its
    count equals the number of NaN entries at every scale.
    """
    design, X, f = _design()
    root = float(np.sqrt(np.finfo(_dtype(x64)).tiny))
    scales = np.geomspace(1e3 * root, 1e-3 * root, 241)
    Y = np.repeat(f[:, None], scales.size, axis=1)
    Y[:N] = scales[None, :] * (1.0 + X[:N, 1:2])
    with jax.enable_x64(x64):
        Yj = jnp.asarray(Y.astype(_dtype(x64)))
        result, caught = _analyze(design, Yj)
        var_zero = np.asarray(jnp.var(Yj[:N], axis=0) == 0)
    nan = _nan_flags(result)
    assert not nan[:, 1:].any()
    assert _curve_counts(caught) == [int(nan[:, 0].sum())]
    # The band exists in this data: more NaN curves than zero variances.
    assert int(nan[:, 0].sum()) > int(var_zero.sum()) > 0


def _numpy_efast(design, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The eFAST estimator written out in float64 NumPy, one column of ``Y``."""
    n = design.n_per_curve
    plan = _frequency_plan(D, n, design.M)
    harmonics = np.arange(1, design.M + 1) * plan.omega_0
    S1, ST = np.empty(D), np.empty(D)
    for d in range(D):
        y = Y[d * n : (d + 1) * n].astype(np.float64)
        F = np.fft.fft(y - y.mean())
        Sp = (np.abs(F[1 : (n + 1) // 2]) / n) ** 2
        V = 2.0 * Sp.sum() + ((np.abs(F[n // 2]) / n) ** 2 if n % 2 == 0 else 0.0)
        S1[d] = 2.0 * Sp[harmonics - 1].sum() / V
        ST[d] = 1.0 - 2.0 * Sp[: plan.analysis_max].sum() / V
    return S1, ST


@X64
@pytest.mark.parametrize("n_per_curve", [193, 256, 1025])
def test_ordinary_data_matches_the_written_out_estimator(x64, n_per_curve):
    """No warning, and the values of a float64 NumPy copy of the estimator."""
    design = efast.sample(UNIT, n_per_curve, seed=3, verbose=False)
    X = np.asarray(design.samples, dtype=np.float64)
    f = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    Y = np.stack([f, 3.0 * f + X[:, 1] - 2.0], axis=-1)
    rtol, atol = (1e-6, 1e-9) if x64 else (1e-4, 1e-5)
    with jax.enable_x64(x64):
        Yj = jnp.asarray(Y.astype(_dtype(x64)))
        result, caught = _analyze(design, Yj)
        ix = efast.indices(design, Yj)
    assert caught == []
    for k in range(2):
        S1, ST = _numpy_efast(design, Y[:, k].astype(_dtype(x64)))
        np.testing.assert_allclose(np.asarray(result.S1)[k], S1, rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(result.ST)[k], ST, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(ix.S1), np.asarray(result.S1), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(ix.ST), np.asarray(result.ST), rtol=rtol, atol=atol)
