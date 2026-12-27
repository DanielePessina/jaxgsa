"""Sobol indices are NaN exactly where their denominator is zero in exact arithmetic.

The rule: an index is NaN when the
denominator its estimator divides by is 0 in exact arithmetic, and only
then. The outputs here are a 0/1 failure flag ``(x1 > 0.8) & (x2 > 0.8)``
on 16 base points. Every A and B output is 0 and one AB row is 1, so the
pooled variance of A and B is exactly 0. Before the exact tests, jaxgsa
returned a Jansen ``ST`` of 8.2e32 (float64) and 1.1e16 (float32) on this
design, a Martinez ``ST`` of 1 and a Janon-Monod ``S1`` of 1, with no
warning.
"""

import warnings
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _engine_support import ENGINES, recorded_warnings

import jaxgsa
from jaxgsa import JaxgsaWarning
from jaxgsa._core.irregular import IrregularResult
from jaxgsa.problem import Problem
from jaxgsa.sobol import SobolSamples
from jaxgsa.sobol._analyze import SobolIndices
from jaxgsa.sobol._chunking import resolve_bootstrap_widths
from jaxgsa.sobol._estimators import (
    ESTIMATORS,
    Estimator,
    moment_width,
    requires_second_order_design,
)
from jaxgsa.sobol._result import SobolResult

PROBLEM = Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)})
ROUTES = (
    "analyze",
    "analyze-skip",
    "analyze-bootstrap",
    "indices",
    "jit-indices",
    "vmap-indices",
    "analyze-K2",
    "analyze-K2-chunk1",
    "jit-indices-K2",
)


def _exact_rule(Y_expanded: np.ndarray, D: int, second: bool, estimator: str):
    """The exact rule on the raw outputs: True where the index is a number.

    The rule does not change under the standardization ``analyze`` applies,
    so it is read off the raw outputs, with exact float equality.
    """
    step = 2 * D + 2 if second else D + 2
    g = Y_expanded.reshape(-1, step)
    A, B, AB = g[:, 0], g[:, -1], g[:, 1 : D + 1]
    BA = g[:, D + 1 : 2 * D + 1]

    def constant(*xs):
        return np.unique(np.concatenate(xs)).size == 1

    first, total = np.ones(D, bool), np.ones(D, bool)
    for j in range(D):
        if estimator == "janon-monod":
            first[j], total[j] = not constant(B, AB[:, j]), not constant(A, AB[:, j])
        elif estimator == "martinez":
            first[j] = not (constant(B) or constant(AB[:, j]))
            total[j] = not (constant(A) or constant(AB[:, j]))
        elif estimator == "azzini-rosati":
            first[j] = total[j] = not (np.all(A == B) and np.all(BA[:, j] == AB[:, j]))
        else:
            first[j] = total[j] = not constant(A, B)
    S2 = None
    if second:
        S2 = (not constant(A, B)) & first[:, None] & first[None, :] & ~np.eye(D, dtype=bool)
    return first, total, S2


def _run(route: str, s: SobolSamples, Y: jax.Array, estimator: Estimator):
    """Return ``(S1, ST, S2)`` of output column 0 through one route."""
    r: SobolResult | IrregularResult | SobolIndices
    y = Y[:, 0]
    a = jaxgsa.sobol.analyze
    if route == "analyze":
        r = a(s, y, estimator=estimator, verbose=False)
    elif route == "analyze-skip":
        r = a(s, y, estimator=estimator, verbose=False, on_invalid="skip")
    elif route == "analyze-bootstrap":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", JaxgsaWarning)
            r = a(s, y, estimator=estimator, verbose=False, n_bootstrap=4, key=0)
    elif route == "indices":
        r = jaxgsa.sobol.indices(s, y, estimator=estimator)
    elif route == "jit-indices":
        r = jax.jit(lambda v: jaxgsa.sobol.indices(s, v, estimator=estimator))(y)
    elif route == "vmap-indices":
        r = jax.vmap(lambda v: jaxgsa.sobol.indices(s, v, estimator=estimator), 1)(Y)
    elif route == "analyze-K2":
        r = a(s, Y, estimator=estimator, verbose=False)
    elif route == "analyze-K2-chunk1":
        r = a(s, Y, estimator=estimator, verbose=False, slice_chunk_size=1)
    else:
        r = jax.jit(lambda v: jaxgsa.sobol.indices(s, v, estimator=estimator))(Y)
    assert isinstance(r, SobolResult | SobolIndices)
    K2 = route in ("vmap-indices", "analyze-K2", "analyze-K2-chunk1", "jit-indices-K2")
    if not K2:
        return r.S1, r.ST, r.S2
    return r.S1[0], r.ST[0], None if r.S2 is None else r.S2[0]


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("second", [False, True], ids=["first-order", "second-order"])
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("route", ROUTES)
def test_nan_exactly_where_the_denominator_is_exactly_zero(route, estimator, second, x64):
    if requires_second_order_design(estimator) and not second:
        pytest.skip("needs BA")
    with jax.enable_x64(x64):
        dt = jnp.float64 if x64 else jnp.float32
        s = jaxgsa.sobol.sample(
            PROBLEM, base_n=16, calc_second_order=second, seed=24, verbose=False
        )
        X = jnp.asarray(s.samples, dt)
        flag = ((X[:, 0] > 0.8) & (X[:, 1] > 0.8)).astype(dt)
        smooth = jnp.sin(X[:, 0]) + 0.7 * X[:, 1] ** 2 + 0.1 * X[:, 2]
        Y = jnp.stack([flag, smooth], axis=1)
        Y_expanded = np.asarray(s.expand_outputs(flag))
        g = Y_expanded.reshape(16, -1)
        assert np.all(g[:, 0] == 0) and np.all(g[:, -1] == 0) and g.max() == 1
        first, total, S2_rule = _exact_rule(Y_expanded, 3, second, estimator)
        S1, ST, S2 = _run(route, s, Y, cast(Estimator, estimator))
    np.testing.assert_array_equal(np.isnan(np.asarray(S1)), ~first)
    np.testing.assert_array_equal(np.isnan(np.asarray(ST)), ~total)
    if second:
        assert S2 is not None and S2_rule is not None
        np.testing.assert_array_equal(np.isnan(np.asarray(S2)), ~S2_rule)
    # Every value that is reported is a plausible index, not a quotient of
    # rounding noise.
    for v in (S1, ST):
        finite = np.asarray(v)[~np.isnan(np.asarray(v))]
        assert np.all(np.abs(finite) < 10.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_nan_estimates_of_an_output_that_varies_warn(engine):
    """A flag that is 1 only in AB rows warns once, and a constant keeps its own warning."""
    s = jaxgsa.sobol.sample(PROBLEM, base_n=16, calc_second_order=False, seed=24, verbose=False)
    X = np.asarray(s.samples)
    flag = ((X[:, 0] > 0.8) & (X[:, 1] > 0.8)).astype(float)
    Y = jnp.asarray(np.stack([flag, X[:, 0], np.full_like(flag, 0.1)], axis=1))
    with recorded_warnings() as caught:
        r = jaxgsa.sobol.analyze(s, Y, engine=engine, verbose=False)
    assert isinstance(r, SobolResult)
    assert np.isnan(np.asarray(r.ST)).all(axis=1).tolist() == [True, False, True]
    constant, undefined = (str(w.message) for w in caught)
    assert "zero variance (k=2)" in constant
    assert "S1 or ST is NaN (outputs: k=0), because" in undefined
    assert caught[1].filename == __file__
    with recorded_warnings() as caught:
        jaxgsa.sobol.analyze(s, Y, engine=engine, on_invalid="skip", verbose=False)
    assert not caught


def test_dropped_bootstrap_draws_warn_once_with_their_count():
    s = jaxgsa.sobol.sample(PROBLEM, base_n=32, calc_second_order=False, seed=2, verbose=False)
    X = np.asarray(s.samples)
    Y = jnp.asarray((X[:, 0] > 0.7) & (X[:, 1] > 0.7), dtype=jnp.result_type(float))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = jaxgsa.sobol.analyze(
            s, Y, n_bootstrap=1000, key=0, keep_replicates=True, verbose=False
        )
    assert isinstance(r, SobolResult) and r.ci is not None and r.ci.replicates is not None
    messages = [str(w.message) for w in caught if issubclass(w.category, JaxgsaWarning)]
    assert len(messages) == 1, messages
    counts = {}
    for name in ("S1", "ST"):
        draws = np.asarray(r.ci.replicates[name])
        nan = np.isnan(draws)
        counts[name] = int((nan & ~nan.all(axis=0)).sum())
    total = sum(counts.values())
    assert total > 0
    assert messages[0].startswith(f"jaxgsa.sobol.analyze: {total} bootstrap draws were NaN")
    assert f"S1: {counts['S1']}, ST: {counts['ST']}" in messages[0]
    assert messages[0].endswith("that are not NaN.")
    assert caught[0].filename == __file__


def test_clean_bootstrap_does_not_warn():
    s = jaxgsa.sobol.sample(PROBLEM, base_n=64, calc_second_order=True, seed=0, verbose=False)
    X = jnp.asarray(s.samples)
    Y = jnp.sin(X[:, 0]) + 0.7 * X[:, 1] ** 2 + 0.1 * X[:, 2]
    with warnings.catch_warnings():
        warnings.simplefilter("error", JaxgsaWarning)
        jaxgsa.sobol.analyze(s, Y, n_bootstrap=200, key=0, verbose=False)


def test_slice_width_counts_the_feature_columns():
    """The automatic slice width shrinks when the moment form has more columns.

    Martinez carries ``D * log2(N)`` test columns, so at the same budget it
    gets fewer slices per call than Saltelli-Jansen.
    """
    base_n, D, itemsize = 4096, 16, 4
    widths = {}
    for est in ("saltelli-jansen", "martinez"):
        widths[est], _ = resolve_bootstrap_widths(
            None, 5000, 1000, base_n, D, False, itemsize, est
        )
    assert moment_width("martinez", False, base_n, D) > moment_width(
        "saltelli-jansen", False, base_n, D
    )
    assert widths["martinez"] < widths["saltelli-jansen"]
