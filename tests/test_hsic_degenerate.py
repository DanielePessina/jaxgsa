"""HSIC indices keep their scale invariance for tiny and huge outputs.

Two bugs are covered:

* The median-heuristic bandwidth was floored at 1e-20, an absolute number.
  Once the output's spread was below about 1e-10, the bandwidth stopped
  scaling with it, the output kernel was almost constant, and the indices
  changed: at N = 256, ``1e-11 * f`` gave ``R2 = [0.286, 0.588, 0.006]``
  where ``f`` gives ``[0.251, 0.552, 0.007]``.
* The zero-variance test compared the rounded ``HSIC(Y, Y)`` with machine
  epsilon. With the almost constant kernel, a varying output was NaN with no
  warning: ``1e-12 * f`` in float32, ``1e-15 * f`` in float64, and float64
  ``0.3 + 1e-14 * x1`` (141 distinct values). The test is now the exact one
  on the outputs that the zero-variance warning makes.

Each output column is also scaled by a power of 2 before the kernel is
built, so its squared distances cannot underflow or overflow. The scaling is
exact, so ordinary data give the same values as before.

The references are a float64 numpy V-statistic with the median heuristic.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.typing import ArrayLike

from jaxgsa import JaxgsaWarning, hsic
from jaxgsa.hsic import HSICResult
from jaxgsa.hsic._analyze import _warn_lost_total
from jaxgsa.problem import Problem

D = 3
N = 128
N_PERMS = 30
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _tolerances(x64: bool) -> tuple[float, float]:
    return (1e-6, 1e-9) if x64 else (1e-4, 1e-5)


def _analyze(X, Y, **kwargs) -> HSICResult:
    """``hsic.analyze`` on a regular ``Y``, narrowed to its result type."""
    r = hsic.analyze(UNIT, X, Y, key=0, n_perms=N_PERMS, verbose=False, **kwargs)
    assert isinstance(r, HSICResult)
    return r


def _warnings_of(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in caught if issubclass(w.category, JaxgsaWarning)]


def _data(x64: bool, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.default_rng(seed).uniform(0.0, 1.0, (N, D))
    f = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 1]
    return X.astype(_dtype(x64)), f


def _centred_kernel(v: np.ndarray) -> np.ndarray:
    """Centred Gaussian kernel, width the median of the non-zero squared distances."""
    d2 = (v[:, None] - v[None, :]) ** 2
    pairs = d2[np.triu_indices(v.size, 1)]
    pairs = pairs[pairs > 0]
    K = np.exp(-d2 / (2.0 * np.median(pairs)))
    H = np.eye(v.size) - 1.0 / v.size
    return H @ K @ H


def _reference(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R2-HSIC and total HSIC (augmented kernels) in float64 numpy."""
    Kc = [_centred_kernel(X[:, d].astype(np.float64)) for d in range(X.shape[1])]
    Lc = _centred_kernel(y.astype(np.float64))
    r2 = np.array([np.sum(K * Lc) / np.sqrt(np.sum(K * K) * np.sum(Lc * Lc)) for K in Kc])
    A = [1.0 + K for K in Kc]
    full = np.prod(A, axis=0)
    t = np.array(
        [
            1.0
            - np.sum(np.prod([a for e, a in enumerate(A) if e != d], axis=0) * Lc)
            / np.sum(full * Lc)
            for d in range(len(A))
        ]
    )
    return r2, t


def _counts(p: ArrayLike) -> np.ndarray:
    """Permutation exceedance counts behind the p-values, as integers."""
    return np.rint(np.asarray(p, np.float64) * (N_PERMS + 1)).astype(int) - 1


# --- 05e items 1 and 2: scale invariance ----------------------------------------


@X64
@pytest.mark.parametrize("scale", [1.0, 1e-11, 1e-12, 1e-15, 2.0**-60, 1e20])
def test_scaled_output_matches_the_float64_reference(x64, scale):
    """``s * f`` gives the indices of ``f``, the same p-values, and no warning.

    Before the fix, 1e-11 moved the indices, 1e-12 (float32) and 1e-15
    (float64) gave NaN with no warning, and 1e20 overflowed the float32
    squared distances. ``2**-60`` (about 9e-19) is near the float32 limit:
    below a spread of about 1e-19 the float32 variance underflows to 0, and
    the slice counts as zero-variance (NaN with the warning).
    """
    X, f = _data(x64)
    dt = _dtype(x64)
    r2_ref, t_ref = _reference(X, f)
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        Xj = jnp.asarray(X)
        base = _analyze(Xj, jnp.asarray(f.astype(dt)))
        got, caught = _warnings_of(lambda: _analyze(Xj, jnp.asarray((scale * f).astype(dt))))
        ix = hsic.indices(UNIT, Xj, jnp.asarray((scale * f).astype(dt)), key=0, n_perms=N_PERMS)
    assert caught == []
    for res in (got, ix):
        np.testing.assert_allclose(np.asarray(res.R2), r2_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(res.T), t_ref, rtol=rtol, atol=atol)
        np.testing.assert_array_equal(_counts(res.p_values), _counts(base.p_values))


# (offset, spread, exponent) for Y = offset + spread * x1. The float values
# take a few hundred steps at most. 2**exponent * (Y - offset) is the same
# step function at an ordinary scale: the subtraction is exact (Sterbenz) and
# the power of 2 is exact.
NEAR = {
    False: [(1e-10, 3e-17, 56)],
    True: [(0.3, 1e-14, 54), (0.3, 1e-12, 54)],
}


@X64
@pytest.mark.parametrize("case", [0, 1])
def test_nearly_constant_output_matches_the_same_steps_at_an_ordinary_scale(x64, case):
    """Float64 ``0.3 + 1e-14 x1`` was NaN with no warning; ``+ 1e-12 x1`` gave 0.888."""
    if case >= len(NEAR[x64]):
        pytest.skip("one float32 case")
    offset, spread, exponent = NEAR[x64][case]
    dt = _dtype(x64)
    X = np.random.default_rng(1).uniform(0.0, 1.0, (N, D)).astype(dt)
    y = (offset + spread * X[:, 0].astype(np.float64)).astype(dt)
    assert np.unique(y).size >= 3
    steps = (y - dt(offset)) * dt(2.0**exponent)
    r2_ref, t_ref = _reference(X, steps)
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        got, caught = _warnings_of(lambda: _analyze(jnp.asarray(X), jnp.asarray(y)))
    assert caught == []
    np.testing.assert_allclose(np.asarray(got.R2), r2_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(got.T), t_ref, rtol=rtol, atol=atol)
    assert float(np.asarray(got.R2)[0]) > 0.9


# --- zero-variance slices: NaN with the warning ----------------------------------


@X64
@pytest.mark.parametrize("policy", ["raise", "skip"])
def test_constant_slice_is_nan_with_the_warning(x64, policy):
    X, f = _data(x64)
    dt = _dtype(x64)
    Y = np.stack([f, np.full_like(f, 0.3), 2.0 * f], axis=1).astype(dt)
    with jax.enable_x64(x64):
        res, caught = _warnings_of(
            lambda: _analyze(jnp.asarray(X), jnp.asarray(Y), on_invalid=policy)
        )
    for name in ("R2", "T", "p_values"):
        v = np.asarray(getattr(res, name))
        assert np.all(np.isnan(v[1])), name
        assert np.all(np.isfinite(v[[0, 2]])), name
    warned = [m for m in caught if "zero variance" in m]
    if policy == "skip":
        assert warned == []
    else:
        assert len(warned) == 1 and "1/3" in warned[0] and "k=1" in warned[0]


# --- ordinary data and gradients -------------------------------------------------


@X64
def test_ordinary_data_matches_the_float64_reference(x64):
    """Three columns: ``f``, ``1000 + f`` and ``0.01 f``."""
    X, f = _data(x64, seed=2)
    dt = _dtype(x64)
    Y = np.stack([f, 1000.0 + f, 0.01 * f], axis=1).astype(dt)
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        res = _analyze(jnp.asarray(X), jnp.asarray(Y))
    for k in range(Y.shape[1]):
        r2_ref, t_ref = _reference(X, Y[:, k])
        np.testing.assert_allclose(np.asarray(res.R2)[k], r2_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(np.asarray(res.T)[k], t_ref, rtol=rtol, atol=atol)


@X64
def test_gradient_scales_with_the_output(x64):
    """The index does not change under ``Y -> s Y``, so its gradient scales by ``1 / s``.

    ``s`` is a power of 2 at the size where the old floor bit. The gradient
    is still taken at a frozen bandwidth.
    """
    X, f = _data(x64)
    dt = _dtype(x64)
    s = 2.0**-40
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        Xj = jnp.asarray(X)

        def total(y):
            ix = hsic.indices(UNIT, Xj, y, key=jax.random.key(0), n_perms=2)
            return jnp.sum(ix.R2) + jnp.sum(ix.T)

        grad = jax.jit(jax.grad(total))
        g1 = np.asarray(grad(jnp.asarray(f.astype(dt))), np.float64)
        gs = np.asarray(grad(jnp.asarray((s * f).astype(dt))), np.float64) * s
    np.testing.assert_allclose(gs, g1, rtol=rtol, atol=atol * np.abs(g1).max())


@pytest.mark.parametrize("policy", ["raise", "skip"])
def test_lost_total_index_warns(policy):
    """A NaN ``T`` beside a finite ``R2`` is reported, except under skip."""
    n = 4096
    rng = np.random.default_rng(0)
    X = rng.random((n, D)).astype(np.float32)
    Y = np.zeros(n, dtype=np.float32)
    Y[7] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = hsic.analyze(
            UNIT,
            jnp.asarray(X),
            jnp.asarray(Y),
            key=0,
            n_perms=1,
            verbose=False,
            on_invalid=policy,
        )
    assert isinstance(r, HSICResult)
    assert np.isfinite(np.asarray(r.R2)).all()
    lost = bool(np.isnan(np.asarray(r.T)).any())
    said = [w for w in caught if "T is NaN for 1 output slice(s)" in str(w.message)]
    # Whether T rounds to NaN here can depend on the CPU; the report must not.
    assert len(said) == int(lost and policy != "skip")


def test_lost_total_warning_counts_slices():
    """Only slices with a finite ``R2`` and a NaN ``T`` count."""
    nan = np.nan
    R2 = jnp.array([[0.1, 0.2], [0.1, 0.2], [nan, nan]])
    T = jnp.array([[0.3, 0.4], [nan, nan], [nan, nan]])
    raw = jnp.ones_like(R2)
    with pytest.warns(JaxgsaWarning, match=r"T is NaN for 1 output slice\(s\)"):
        _warn_lost_total(R2, T, raw, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_lost_total(R2[::2], T[::2], raw[::2], 2)
        # A NaN in the data is not a rounding loss.
        _warn_lost_total(R2, T, jnp.full_like(raw, nan), 2)


# --- wide bandwidths ---------------------------------------------------------------


@pytest.mark.parametrize("bandwidth", [70.0, 100.0, 300.0])
def test_wide_bandwidth_keeps_first_order_indices_in_float32(bandwidth):
    """A varying input with a nearly flat kernel is not a constant input.

    ``HSIC(x, x)`` falls below machine epsilon near ``bandwidth=70``. R2 was
    then exactly 0 for every input.
    """
    X, f = _data(False)
    with jax.enable_x64(True):
        ref = _analyze(jnp.asarray(X, jnp.float64), jnp.asarray(f), bandwidth=bandwidth)
        r2_ref, p_ref = np.asarray(ref.R2), np.asarray(ref.p_values)
    assert r2_ref.max() > 0.4
    with jax.enable_x64(False):
        res, caught = _warnings_of(
            lambda: _analyze(jnp.asarray(X), jnp.asarray(f, jnp.float32), bandwidth=bandwidth)
        )
        np.testing.assert_allclose(np.asarray(res.R2), r2_ref, atol=1e-3)
        assert np.isfinite(np.asarray(res.p_values)).all() and np.isfinite(p_ref).all()
    assert not any("R2 and p_values are NaN" in m for m in caught)


@X64
@pytest.mark.parametrize("policy", ["raise", "skip"])
def test_kernel_lost_to_rounding_is_nan_with_a_warning(x64, policy):
    """A kernel that is mostly rounding error gives NaN, never a number.

    The constant input keeps its exact 0, and the constant output slice is
    not counted: it has its own warning.
    """
    X, f = _data(x64)
    X[:, 2] = 0.5
    Y = np.stack([f, np.full_like(f, 0.3)], axis=1).astype(_dtype(x64))
    bandwidth = 1e8 if x64 else 3e3
    with jax.enable_x64(x64):
        res, caught = _warnings_of(
            lambda: _analyze(
                jnp.asarray(X), jnp.asarray(Y), bandwidth=bandwidth, on_invalid=policy
            )
        )
        R2, p = np.asarray(res.R2), np.asarray(res.p_values)
    assert np.isnan(R2[0, :2]).all() and np.isnan(p[0, :2]).all()
    np.testing.assert_allclose(R2[0, 2], 0.0, atol=1e-12)
    assert np.isnan(R2[1]).all()
    said = [m for m in caught if "R2 and p_values are NaN" in m]
    assert len(said) == int(policy != "skip")
    assert all("in 1 output slice(s)" in m for m in said)


@X64
def test_gradient_is_finite_with_a_constant_input(x64):
    """The masked R2 of a constant input does not put NaN into the gradient."""
    X, f = _data(x64)
    X[:, 2] = 0.5
    with jax.enable_x64(x64):
        Xj = jnp.asarray(X)

        def total(y):
            return jnp.sum(hsic.indices(UNIT, Xj, y, key=jax.random.key(0), n_perms=2).R2)

        grad = np.asarray(jax.jit(jax.grad(total))(jnp.asarray(f.astype(_dtype(x64)))))
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0


def test_nan_output_gives_nan_p_values_under_propagate():
    """A NaN statistic is not a significant one, and it is not a rounding loss."""
    X, f = _data(False)
    y = f.astype(np.float32)
    y[3] = np.nan
    res, caught = _warnings_of(
        lambda: _analyze(jnp.asarray(X), jnp.asarray(y), on_invalid="propagate")
    )
    assert np.isnan(np.asarray(res.p_values)).all()
    assert not any("rounds to 0" in m or "rounding error" in m for m in caught)


def test_input_outside_its_distribution_is_nan_and_the_warning_says_why():
    """Far in the tail every value maps to one point, but the input does vary."""
    problem = Problem.from_dict({"x1": (0.0, 1.0), "x2": (-1e12, 1.0)})
    X, f = _data(False)
    with pytest.warns(JaxgsaWarning, match="check that X lies inside its declared"):
        res = hsic.analyze(
            problem,
            jnp.asarray(X[:, :2]),
            jnp.asarray(f, jnp.float32),
            key=0,
            n_perms=N_PERMS,
            verbose=False,
        )
    assert isinstance(res, HSICResult)
    R2 = np.asarray(res.R2)
    assert np.isfinite(R2[0]) and np.isnan(R2[1])
