"""Warnings on constant output slices: no false fit-quality warnings, and "skip" is silent.

Two fixes are covered.

* pce and shapley read their fit-quality checks off the rounded ``std(Y)``
  of a constant slice (about 1e-17 for ``Y = 0.3`` in float64), and the ridge
  check read indices fitted to rounding error. On ``Y = 0.3`` at N = 256,
  float64 warned "doubling the ridge moves ST by 6.5e-02" and "cv_rmse is
  10.25 times std(Y)", float32 "cv_rmse is 1.19 times std(Y)", next to the
  correct zero-variance warning. Under ``on_invalid="skip"`` only the false
  ones were left. The bootstrap had the same fault: a 0.1/0.3 output whose
  resample drew only 0.1 counted as a replicate "the ridge dominates".
* kucherenko, dgsm and the eFAST per-curve check warned about constant
  slices under ``on_invalid="skip"``. Every method that goes through
  ``prepare()`` skips that warning there, as the docs promise. The NaN values
  do not depend on the policy.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa import JaxgsaWarning, OnInvalid
from jaxgsa.problem import Problem

D = 3
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
ZERO_VARIANCE = "zero variance"


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _messages(fn: Callable[[], Any]) -> tuple[Any, list[str]]:
    """Call ``fn`` and return its result and its JaxgsaWarning messages."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    return result, [str(w.message) for w in caught if issubclass(w.category, JaxgsaWarning)]


def _inputs(x64: bool, n: int = 256) -> jax.Array:
    return jnp.asarray(np.random.default_rng(0).uniform(0.0, 1.0, (n, D)).astype(_dtype(x64)))


SURROGATES = {"pce": jaxgsa.pce.analyze, "shapley": jaxgsa.shapley.analyze}


# --- item 1: no fit-quality warning computed from a constant slice ----------


@X64
@pytest.mark.parametrize("method", list(SURROGATES))
@pytest.mark.parametrize("c", [0.1, 0.3, 1000.1])
def test_constant_output_gives_only_the_zero_variance_warning(method, c, x64):
    with jax.enable_x64(x64):
        X = _inputs(x64)
        Y = jnp.full(256, c, _dtype(x64))
        result, messages = _messages(lambda: SURROGATES[method](UNIT, X, Y, verbose=False))
    assert len(messages) == 1, messages
    assert ZERO_VARIANCE in messages[0]
    assert np.isnan(np.asarray(result.ST)).all()


@X64
@pytest.mark.parametrize("method", list(SURROGATES))
@pytest.mark.parametrize("c", [0.1, 0.3, 1000.1])
def test_constant_output_under_skip_gives_no_warning(method, c, x64):
    with jax.enable_x64(x64):
        X = _inputs(x64)
        Y = jnp.full(256, c, _dtype(x64))
        result, messages = _messages(
            lambda: SURROGATES[method](UNIT, X, Y, on_invalid="skip", verbose=False)
        )
    assert messages == []
    assert np.isnan(np.asarray(result.ST)).all()


def _additive_cubic(X: jax.Array) -> jax.Array:
    return X[:, 0] + 2 * X[:, 1] ** 2 + 0.5 * X[:, 2] ** 3


def test_a_constant_slice_does_not_hide_a_ridge_warning_on_another_slice():
    """The mask skips the constant slice only (float64; the check is float64 only).

    Inputs on [0, 0.3] with ``ridge=1e-8`` make the ridge set the fit of the
    varying slice, as in ``test_pce_ridge_dtype.py``.
    """
    with jax.enable_x64(True):
        X = jnp.asarray(np.random.default_rng(0).uniform(0.0, 0.3, (4096, D)))
        Y = jnp.stack([_additive_cubic(X), jnp.full(4096, 0.3)], axis=1)
        result, messages = _messages(
            lambda: jaxgsa.pce.analyze(UNIT, X, Y, order=6, ridge=1e-8, verbose=False)
        )
    assert [m for m in messages if "indices depend on the ridge" in m], messages
    assert len([m for m in messages if ZERO_VARIANCE in m]) == 1
    ST = np.asarray(result.ST)
    assert np.isfinite(ST[0]).all() and np.isnan(ST[1]).all()


def test_a_constant_slice_does_not_hide_a_cv_warning_on_another_slice():
    """An overfit on 10 rows still warns when a constant slice sits next to it."""
    problem = Problem.from_dict({f"x{i + 1}": (-np.pi, np.pi) for i in range(D)})
    with jax.enable_x64(True):
        X = jnp.asarray(np.random.default_rng(3).uniform(-np.pi, np.pi, (10, D)))
        f = jnp.sin(X[:, 0]) + 7.0 * jnp.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * jnp.sin(X[:, 0])
        Y = jnp.stack([f, jnp.full(10, 0.3)], axis=1)
        _, messages = _messages(
            lambda: jaxgsa.pce.analyze(problem, X, Y, order=2, fit_ratio=1.0, verbose=False)
        )
    assert [m for m in messages if "cv_rmse is" in m], messages


def test_constant_bootstrap_resamples_give_no_ridge_warning():
    """A 0.1/0.3 output, N = 32, two points at 0.3 (float64).

    9 of the 60 resamples draw only 0.1. Before, each counted as a replicate
    whose indices depend on the ridge ("in 9 of 60 bootstrap replicates").
    Their draws are NaN; the dropped-draw warning reports them instead.
    """
    with jax.enable_x64(True):
        X = np.random.default_rng(1).uniform(0.0, 1.0, (32, D))
        flag = (X[:, 0] > 0.8) & (X[:, 1] > 0.8)
        assert int(flag.sum()) == 2
        Y = jnp.asarray(np.where(flag, 0.3, 0.1))
        result, messages = _messages(
            lambda: jaxgsa.pce.analyze(
                UNIT, jnp.asarray(X), Y, n_bootstrap=60, key=0, keep_replicates=True, verbose=False
            )
        )
    assert not [m for m in messages if "doubling the ridge" in m], messages
    assert result.ci is not None and result.ci.replicates is not None
    constant = np.isnan(np.asarray(result.ci.replicates["ST"])).all(axis=1)
    assert int(constant.sum()) == 9
    assert len([m for m in messages if "bootstrap draws were NaN" in m]) == 1


# --- item 2: the constant-slice warnings respect on_invalid="skip" ----------


def _kucherenko(x64: bool, policy: OnInvalid) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", JaxgsaWarning)  # the independent-problem notice
        design = jaxgsa.kucherenko.sample(UNIT, base_n=64, seed=0, verbose=False)
    Y = jnp.full(design.n_runs, 0.3, _dtype(x64))
    return jaxgsa.kucherenko.analyze(design, Y, on_invalid=policy, verbose=False)


def _dgsm_given(x64: bool, policy: OnInvalid) -> Any:
    X = _inputs(x64)
    Y = jnp.full(256, 0.3, _dtype(x64))
    dfdx = jnp.zeros((256, D), _dtype(x64))
    return jaxgsa.dgsm.analyze(UNIT, X, Y=Y, dfdx=dfdx, on_invalid=policy, verbose=False)


def _dgsm_fn(x64: bool, policy: OnInvalid) -> Any:
    return jaxgsa.dgsm.analyze(
        UNIT, _inputs(x64), fn=lambda x: 0.3 + 0.0 * x[0], on_invalid=policy, verbose=False
    )


def _efast_curve(x64: bool, policy: OnInvalid) -> Any:
    """x1's search curve set to 0.1; the slice as a whole varies."""
    design = jaxgsa.efast.sample(UNIT, 256, seed=0, verbose=False)
    X = np.asarray(design.samples, dtype=np.float64)
    y = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 1]
    y[:256] = 0.1
    return jaxgsa.efast.analyze(
        design, jnp.asarray(y.astype(_dtype(x64))), on_invalid=policy, verbose=False
    )


# (call, the warning it gives under "raise", the field checked for NaN, the
# other warnings the run gives under both policies)
GATED: dict[str, tuple[Callable[[bool, OnInvalid], Any], str, str, tuple[str, ...]]] = {
    "kucherenko": (_kucherenko, "output has zero variance", "ST", ()),
    "dgsm-given": (_dgsm_given, "output has zero variance", "upper_bound", ("lower_bound is",)),
    "dgsm-fn": (_dgsm_fn, "output has zero variance", "upper_bound", ("lower_bound is",)),
    "efast-curve": (_efast_curve, "search-curve/output slice(s) have zero variance", "S1", ()),
}


@X64
@pytest.mark.parametrize("case", list(GATED))
def test_skip_silences_only_the_constant_slice_warning(case, x64):
    call, gated, field, others = GATED[case]
    with jax.enable_x64(x64):
        raised, raise_messages = _messages(lambda: call(x64, "raise"))
        skipped, skip_messages = _messages(lambda: call(x64, "skip"))
    # Under "raise" the warning fires once; under "skip" it does not.
    assert len([m for m in raise_messages if gated in m]) == 1, raise_messages
    assert not [m for m in skip_messages if ZERO_VARIANCE in m], skip_messages
    # Every other warning is the same under both policies.
    assert [m for m in raise_messages if gated not in m] == skip_messages
    for other in others:
        assert [m for m in skip_messages if other in m], skip_messages
    # The values do not depend on the policy.
    a, b = np.asarray(getattr(raised, field)), np.asarray(getattr(skipped, field))
    assert np.isnan(a).any()
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    rtol = 1e-4 if a.dtype == np.float32 else 1e-6
    np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=rtol)
