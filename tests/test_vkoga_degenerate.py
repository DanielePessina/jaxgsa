"""VKOGA on constant outputs and on bootstrap resamples with constant outputs.

An output that is exactly 0.0 or 1.0 everywhere centres to exact zeros, so
the greedy selects no centre. The fitted state was then sliced to 0 columns,
and the reshape in the block-mean evaluator raised ``ZeroDivisionError``.
The block-mean evaluator runs for a float64 fit, and for a float32 fit under
x64, so float32 with x64 off did not raise. A 0/1 output whose bootstrap
resample drew only zeros raised the same way.

A resample with equal outputs that are not 0.0 or 1.0 (a two-valued output
0.1 or 0.3 that drew only 0.1) did not raise. Its surrogate is fitted to
round-off, and its variance is round-off too, so its draws were finite
nonsense: about 1.0 for every input in float64. Each resample is now tested
for zero variance with the test of the zero-variance warning, and its
indices are NaN there. The same test stops the ``S_U`` clip warning on a
constant output, which the round-off ratios set off.
"""

from __future__ import annotations

import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import JaxgsaWarning, vkoga
from jaxgsa._core.dependence import draws_for
from jaxgsa.problem import Problem
from jaxgsa.vkoga import VKOGAResult
from jaxgsa.vkoga import _analyze as vkoga_analyze
from jaxgsa.vkoga._indices import estimate_correlated_indices

D = 3
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
CORRELATED = UNIT.with_correlation(np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]))
FIELDS = ("S_TC", "S_TU", "S_U", "S_C", "S_IU")
# (x64, dtype): float32 with x64 off never reached the reshape that raised;
# float32 data under x64 did.
MODES = {
    "float32": (False, np.float32),
    "float32-x64": (True, np.float32),
    "float64": (True, np.float64),
}
MODE = pytest.mark.parametrize("mode", list(MODES))
RESAMPLE_WARNING = re.compile(r"jaxgsa\.vkoga: (\d+) of (\d+) bootstrap replicates drew rows")


def _analyze(
    problem, X, Y, n_outer=32, n_inner=16, n_variance=512, **kwargs
) -> tuple[VKOGAResult, list[str]]:
    """``vkoga.analyze`` with its JaxgsaWarnings, the single-precision one left out."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = vkoga.analyze(
            problem,
            X,
            Y,
            key=0,
            n_outer=n_outer,
            n_inner=n_inner,
            n_variance=n_variance,
            max_centers=40,
            verbose=False,
            **kwargs,
        )
    assert isinstance(result, VKOGAResult)
    messages = [
        str(w.message)
        for w in caught
        if issubclass(w.category, JaxgsaWarning) and "single precision" not in str(w.message)
    ]
    return result, messages


@MODE
@pytest.mark.parametrize("c", [0.0, 1.0, 0.1])
def test_constant_output_gives_nan_and_one_warning(mode, c):
    x64, dt = MODES[mode]
    X = np.random.default_rng(0).uniform(0.0, 1.0, (128, D)).astype(dt)
    with jax.enable_x64(x64):
        result, messages = _analyze(UNIT, jnp.asarray(X), jnp.full(128, c, dt))
        predicted = np.asarray(result.predict(jnp.asarray(X[:8])))
    for name in FIELDS:
        assert np.isnan(np.asarray(getattr(result, name))).all(), name
    assert len(messages) == 1, messages
    assert "zero variance" in messages[0]
    if c in (0.0, 1.0):
        assert result.n_centers == 0
    # With no centre the padding rows carry zero coefficients: the surrogate
    # is the training mean.
    np.testing.assert_allclose(predicted, c, rtol=1e-6 if dt is np.float64 else 1e-5, atol=1e-7)


@pytest.mark.parametrize("mode", ["float32-x64", "float64"])
def test_constant_output_with_bootstrap_runs(mode):
    x64, dt = MODES[mode]
    X = np.random.default_rng(0).uniform(0.0, 1.0, (64, D)).astype(dt)
    with jax.enable_x64(x64):
        result, messages = _analyze(UNIT, jnp.asarray(X), jnp.ones(64, dt), n_bootstrap=3)
    assert len(messages) == 1, messages
    assert "zero variance" in messages[0]
    for name in FIELDS:
        assert np.isnan(np.asarray(getattr(result, f"{name}_conf"))).all(), name


@pytest.mark.parametrize("c", [0.1, 1000.1])
def test_constant_output_gives_no_clip_warning(c):
    """Float64 ``Y = 0.1``: the surrogate's variance is about 1e-34, not 0.

    The ratios of round-off came out near 1 and set off "S_TC exceeded S_TU
    by up to 1", on a slice the zero-variance warning already reports. The
    nested sample sizes are those at which the old code warned.
    """
    X = np.random.default_rng(0).uniform(0.0, 1.0, (128, D))
    with jax.enable_x64(True):
        result, messages = _analyze(
            UNIT, jnp.asarray(X), jnp.full(128, c), n_outer=64, n_inner=32, n_variance=1024
        )
    assert len(messages) == 1, messages
    assert "zero variance" in messages[0]
    for name in FIELDS:
        assert np.isnan(np.asarray(getattr(result, name))).all(), name


@MODE
@pytest.mark.parametrize("levels", [(0.0, 1.0), (0.1, 0.3)], ids=["0-1", "0.1-0.3"])
def test_bootstrap_draws_are_nan_exactly_for_constant_resamples(mode, levels, monkeypatch):
    """A rare flag at N = 32: 2 ones, 20 resamples, 5 of them draw no 1."""
    x64, dt = MODES[mode]
    X = np.random.default_rng(1).uniform(0.0, 1.0, (32, D))
    flag = (X[:, 0] > 0.8) & (X[:, 1] > 0.8)
    assert int(flag.sum()) == 2
    Y = np.where(flag, levels[1], levels[0]).astype(dt)
    trained: list[np.ndarray] = []
    fit = vkoga_analyze._fit_and_estimate

    def spy(U, Y_flat, **kwargs):
        trained.append(np.asarray(Y_flat))
        return fit(U, Y_flat, **kwargs)

    monkeypatch.setattr(vkoga_analyze, "_fit_and_estimate", spy)
    with jax.enable_x64(x64):
        result, messages = _analyze(
            UNIT, jnp.asarray(X.astype(dt)), jnp.asarray(Y), n_bootstrap=20, keep_replicates=True
        )
    # The first fit is the point estimate; the others are the replicates.
    assert len(trained) == 21
    constant = np.array([np.unique(rows).size == 1 for rows in trained[1:]])
    assert int(constant.sum()) == 5
    assert result.ci is not None and result.ci.replicates is not None
    for name in FIELDS:
        draws = np.asarray(result.ci.replicates[name])  # (20, D)
        assert np.array_equal(np.isnan(draws).any(axis=1), constant), name
        assert np.isnan(draws[constant]).all(), name
        assert np.isfinite(np.asarray(getattr(result, f"{name}_conf"))).all(), name
    counts = [
        (int(m.group(1)), int(m.group(2))) for s in messages if (m := RESAMPLE_WARNING.match(s))
    ]
    assert counts == [(int(constant.sum()), 20)]
    assert not [m for m in messages if "singular kernel fit" in m]
    # vkoga keeps its own replicate warning; the shared one would repeat it.
    assert not [m for m in messages if "bootstrap draws were NaN" in m]


def _predict(U: np.ndarray) -> np.ndarray:
    """A fixed two-output surrogate for the estimator unit tests."""
    return np.stack([np.sin(2 * np.pi * U[:, 0]) + U[:, 1] ** 2, U[:, 0] + 2.0 * U[:, 2]], axis=1)


def _estimate(problem: Problem, zero_variance: np.ndarray | None = None):
    """``estimate_correlated_indices`` on the fixed surrogate."""
    return estimate_correlated_indices(
        problem=problem,
        draws=draws_for(problem),
        predict=_predict,
        n_outer=32,
        n_inner=16,
        n_variance=256,
        entropy=0,
        batch_size=None,
        zero_variance=zero_variance,
    )


@pytest.mark.parametrize("problem", [UNIT, CORRELATED], ids=["independent", "correlated"])
def test_zero_variance_mask_is_nan_on_its_slices_only(problem):
    plain = _estimate(problem)
    none_set = _estimate(problem, np.zeros(2, dtype=bool))
    first = _estimate(problem, np.array([True, False]))
    for name in FIELDS:
        ref = getattr(plain, name)
        assert np.isfinite(ref).all(), name
        np.testing.assert_allclose(getattr(none_set, name), ref, rtol=1e-6, atol=1e-9)
        assert np.isnan(getattr(first, name)[0]).all(), name
        np.testing.assert_allclose(getattr(first, name)[1], ref[1], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(first.variance, plain.variance, rtol=1e-6)


@pytest.mark.parametrize("mode", ["float32", "float64"])
def test_ordinary_bootstrap_has_no_replicate_warning(mode):
    x64, dt = MODES[mode]
    X = np.random.default_rng(2).uniform(0.0, 1.0, (128, D))
    Y = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 2]
    with jax.enable_x64(x64):
        result, messages = _analyze(
            UNIT, jnp.asarray(X.astype(dt)), jnp.asarray(Y.astype(dt)), n_bootstrap=3
        )
    assert messages == []
    for name in FIELDS:
        assert np.isfinite(np.asarray(getattr(result, name))).all(), name
        assert np.isfinite(np.asarray(getattr(result, f"{name}_conf"))).all(), name
