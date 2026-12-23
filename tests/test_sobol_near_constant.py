"""Sobol indices that are large because their denominator is nearly 0 are reported.

The outputs are a 0/1 flag of ``x1`` and ``x2`` plus ``eps * x3``. Where every
A and B row has the same flag, the denominator is about ``eps**2``, while some
AB rows carry the other flag. The index is then huge in exact arithmetic too.
``analyze`` keeps it and warns, for bootstrap draws and for point estimates.

A point estimate counts if its absolute value is above 10. A bootstrap draw
counts if its denominator is also below 1e-5 of the output variance. The
expected draw counts use float64 variances of the raw outputs over the same
rows, computed here, so they do not depend on the moment form the bootstrap
uses.
"""

import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa import JaxgsaWarning
from jaxgsa._core.bootstrap import draw_rows, resample_keys
from jaxgsa.problem import Problem
from jaxgsa.sobol import SobolSamples
from jaxgsa.sobol._estimators import Estimator, count_near_constant
from jaxgsa.sobol._result import SobolResult

PROBLEM = Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)})
D = 3
DRAWS = re.compile(r"(\d+) bootstrap draws, from (\d+) of (\d+) resamples, are above 10 ")
POINTS = re.compile(r"(\d+) point estimates are above 10 ")

CASES: list[tuple[Estimator, bool]] = [
    ("saltelli-jansen", False),
    ("jansen", False),
    ("mauntz-kucherenko", False),
    ("saltelli-jansen", True),
    ("janon-monod", True),
    ("martinez", True),
    ("azzini-rosati", True),
]
both_dtypes = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])


def _design(base_n: int, seed: int, second: bool) -> SobolSamples:
    return jaxgsa.sobol.sample(
        PROBLEM, base_n=base_n, calc_second_order=second, seed=seed, verbose=False
    )


def _x(s: SobolSamples) -> np.ndarray:
    return np.asarray(s.samples, np.float64)


def _and(X: np.ndarray, c: float = 0.7) -> np.ndarray:
    return ((X[:, 0] > c) & (X[:, 1] > c)).astype(np.float64)


def _xor(X: np.ndarray, c: float = 0.7) -> np.ndarray:
    """A flag for which the Azzini-Rosati denominator can be nearly 0 too."""
    return ((X[:, 0] > c) ^ (X[:, 1] > c)).astype(np.float64)


def _analyze(s: SobolSamples, Y: np.ndarray, x64: bool, **kwargs) -> tuple[SobolResult, list[str]]:
    """Run ``analyze`` and return the result and its warnings that name a large value."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = jaxgsa.sobol.analyze(
            s, jnp.asarray(Y, jnp.float64 if x64 else jnp.float32), verbose=False, **kwargs
        )
    assert isinstance(r, SobolResult)
    near = [w for w in caught if "above 10 in absolute value" in str(w.message)]
    assert all(issubclass(w.category, JaxgsaWarning) and w.filename == __file__ for w in near)
    return r, [str(w.message) for w in near]


def _expected(
    s: SobolSamples, y: np.ndarray, estimator: str, rows: np.ndarray, fields: dict
) -> np.ndarray:
    """Count the large indices with a small denominator, per row of ``rows``.

    ``S1`` and ``ST`` are tested against the estimator's own denominators.

    Args:
        s: The design.
        y: Outputs of one slice, one per unique run.
        estimator: The estimator name.
        rows: Base rows of each resample, shape ``(R, N)``.
        fields: The library's ``S1``, ``ST`` and maybe ``S2``, resample first.
    """
    second = s.calc_second_order
    full = np.asarray(y, np.float64)[np.asarray(s.expanded_to_unique)]
    g = full.reshape(-1, 2 * D + 2 if second else D + 2)
    A, B = g[:, 0][rows], g[:, -1][rows]
    limit = 1e-5 * full.var()
    pooled = np.concatenate([A, B], axis=1).var(axis=1) < limit
    first = total = np.repeat(pooled[:, None], D, axis=1)
    AB = g[:, 1 : D + 1][rows]
    A3, B3 = (np.broadcast_to(x[..., None], AB.shape) for x in (A, B))
    if estimator == "azzini-rosati":
        BA = g[:, D + 1 : -1][rows]
        first = total = ((A3 - B3) ** 2 + (BA - AB) ** 2).mean(axis=1) / 4 < limit
    elif estimator == "janon-monod":
        first, total = (np.concatenate([x, AB], axis=1).var(axis=1) < limit for x in (B3, A3))
    elif estimator == "martinez":
        first, total = (x.std(axis=1) * AB.std(axis=1) < limit for x in (B3, A3))
    count = np.zeros(len(rows), dtype=int)
    for name, value in fields.items():
        large = np.abs(np.nan_to_num(np.asarray(value), nan=0.0)) > 10
        if name == "S2":
            small = pooled[:, None, None] | first[:, :, None] | first[:, None, :]
            count += np.triu(small & large, 1).sum(axis=(1, 2))
        else:
            count += ((first if name == "S1" else total) & large).sum(axis=1)
    return count


def _n_large(r: SobolResult) -> int:
    """Count the point estimates above 10 in absolute value, each S2 pair once."""
    with np.errstate(invalid="ignore"):
        n = sum(int((np.abs(np.asarray(v)) > 10).sum()) for v in (r.S1, r.ST))
        if r.S2 is not None:
            n += int(np.triu(np.abs(np.asarray(r.S2)) > 10, 1).sum())
    return n


def _resample_rows(n: int, R: int, key: int) -> np.ndarray:
    keys = resample_keys(jax.random.key(key), R)
    return np.asarray(jax.vmap(lambda k: draw_rows(k, n))(keys))


@pytest.mark.parametrize("ci_method", ["quantile", "gaussian"])
@both_dtypes
@pytest.mark.parametrize(
    ("estimator", "second", "flag", "seed"),
    [(*case, _and, 5) for case in CASES] + [("azzini-rosati", True, _xor, 3)],
)
def test_large_draws_warn_with_their_count(estimator, second, flag, seed, x64, ci_method):
    R, key = 200, 1
    with jax.enable_x64(x64):
        s = _design(16, seed, second)
        # eps is large enough that the small variances are far above the
        # float32 rounding of the raw-moment variance (about 1e-7).
        Y = flag(_x(s)) + 2e-3 * _x(s)[:, 2]
        r, messages = _analyze(
            s,
            Y,
            x64,
            estimator=estimator,
            n_bootstrap=R,
            key=key,
            ci_method=ci_method,
            keep_replicates=True,
        )
        assert r.ci is not None and r.ci.replicates is not None
        count = _expected(s, Y, estimator, _resample_rows(16, R, key), dict(r.ci.replicates))
    assert count.any()
    assert len(messages) == 1, messages
    match = DRAWS.search(messages[0])
    assert match is not None, messages[0]
    assert [int(g) for g in match.groups()] == [count.sum(), np.count_nonzero(count), R]
    assert f"the {ci_method!r} intervals" in messages[0]


@both_dtypes
def test_reproduction(x64):
    """The bug report: Jansen, 32 base points, ``eps = 1e-6``, 3 tiny-variance resamples.

    In float32 the variance of such a resample is about one rounding unit, so
    it can round to 0 or below, and the draw is then NaN. How many of the 3 do
    so depends on the summation order, so only the sum is fixed.
    """
    with jax.enable_x64(x64):
        s = _design(32, 2, False)
        Y = _and(_x(s)) + 1e-6 * _x(s)[:, 2]
        r, messages = _analyze(
            s, Y, x64, estimator="jansen", n_bootstrap=1000, key=0, keep_replicates=True
        )
    assert r.ci is not None and r.ci.replicates is not None
    ST = np.asarray(r.ci.replicates["ST"])
    n_nan = int(np.isnan(ST).any(axis=1).sum())
    n_large = int((np.nan_to_num(np.abs(ST), nan=0.0) > 1e6).any(axis=1).sum())
    assert n_nan + n_large == 3
    match = DRAWS.search(messages[0]) if messages else None
    assert (int(match.group(2)) if match else 0) == n_large
    if x64:
        assert n_large == 3


def test_multi_output_counts_each_slice():
    R, key = 200, 1
    with jax.enable_x64(True):
        s = _design(16, 1, False)
        X = _x(s)
        Y = np.stack([_and(X) + 1e-6 * X[:, 2], X.sum(axis=1), _and(X) + 1e-4 * X[:, 2]], axis=1)
        rows = _resample_rows(16, R, key)
        for width in (None, 2):
            r, messages = _analyze(
                s, Y, True, n_bootstrap=R, key=key, keep_replicates=True, slice_chunk_size=width
            )
            assert r.ci is not None and r.ci.replicates is not None
            count = sum(
                _expected(
                    s,
                    Y[:, k],
                    "saltelli-jansen",
                    rows,
                    {name: v[:, k] for name, v in r.ci.replicates.items()},
                )
                for k in range(3)
            )
            assert len(messages) == 1
            match = DRAWS.search(messages[0])
            assert match is not None
            assert [int(g) for g in match.groups()] == [np.sum(count), np.count_nonzero(count), R]


ORDINARY = {
    "ishigami": lambda X: (
        np.sin(X[:, 0]) + 7 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])
    ),
    "linear": lambda X: X[:, 0] + 2 * X[:, 1] + 3 * X[:, 2],
    "flag": _and,
    "smooth plus rare flag": lambda X: X.sum(axis=1) + 10.0 * _and(X, 0.9),
}


@both_dtypes
@pytest.mark.parametrize("model", list(ORDINARY))
def test_ordinary_outputs_do_not_warn(model, x64):
    with jax.enable_x64(x64):
        for estimator, second in CASES:
            s = _design(16, 0, second)
            X = (_x(s) - 0.5) * 2 * np.pi if model == "ishigami" else _x(s)
            _, messages = _analyze(
                s, ORDINARY[model](X), x64, estimator=estimator, n_bootstrap=200, key=0
            )
            assert messages == [], estimator


@both_dtypes
@pytest.mark.parametrize(
    ("model", "base_n", "seed"),
    [
        (lambda X: 1.0 / X[:, 0], 512, 1),
        (lambda X: np.exp(20 * X[:, 0]) + X[:, 1], 16, 0),
        (lambda X: np.exp(50 * X[:, 0]) + X[:, 1], 16, 0),
    ],
    ids=["1/x1", "exp20", "exp50"],
)
def test_heavy_tails_with_ordinary_draws_do_not_warn(model, base_n, seed, x64):
    """These resamples have a small share of the variance, but their draws are near 1."""
    with jax.enable_x64(x64):
        s = _design(base_n, seed, False)
        _, messages = _analyze(
            s, model(_x(s)), x64, estimator="jansen", n_bootstrap=1000, key=seed
        )
    assert messages == []


@both_dtypes
@pytest.mark.parametrize("n_bootstrap", [0, 50])
@pytest.mark.parametrize(("estimator", "second"), CASES)
def test_large_point_estimates_warn(estimator, second, n_bootstrap, x64):
    """No A or B row of this design has the flag, but some AB rows do.

    The second output is ordinary and the third is the first one, so the
    count is twice the count of one output.
    """
    with jax.enable_x64(x64):
        s = _design(16, 24, second)
        X = _x(s)
        y = _and(X, 0.8) + 1e-3 * X[:, 2]
        Y = np.stack([y, X.sum(axis=1), y], axis=1)
        r, messages = _analyze(
            s, Y, x64, estimator=estimator, n_bootstrap=n_bootstrap, key=1, slice_chunk_size=2
        )
    assert len(messages) == 1
    match = POINTS.search(messages[0])
    assert match is not None and int(match.group(1)) == _n_large(r) > 0
    assert "outputs: k=0, k=2)" in messages[0]
    assert "between 0 and 1" in messages[0]


def test_large_point_estimate_with_a_larger_denominator_warns():
    """The denominator is above 1e-5 of the output variance, the index is about 1900."""
    problem = Problem.from_dict(dict.fromkeys(PROBLEM.names, (0.0, 1.0)), output_names=("mass",))
    s = jaxgsa.sobol.sample(problem, base_n=32, calc_second_order=False, seed=3, verbose=False)
    X = _x(s)
    y = ((X[:, 0] > 0.97) & (X[:, 1] > 0.5)) + 0.01 * X[:, 2]
    r, messages = _analyze(s, y[:, None], False)
    large = (np.abs(np.asarray(r.S1)) > 10) | (np.abs(np.asarray(r.ST)) > 10)
    names = ", ".join(np.array(problem.names)[large.reshape(-1, D).any(axis=0)])
    assert len(messages) == 1
    assert f"{_n_large(r)} point estimates are above 10 " in messages[0]
    assert f"(inputs: {names}; outputs: k=0 ('mass'))" in messages[0]
    assert _analyze(s, y[:, None], False, on_invalid="skip")[1] == []


def test_large_azzini_rosati_point_estimate_warns():
    """``A == B`` and ``BA_j == AB_j`` up to ``eps``, with ``AB_j`` far from ``A``."""
    with jax.enable_x64(True):
        s = _design(4, 0, True)
        g = np.zeros((4, 2 * D + 2))
        g[:, 1 : 2 * D + 1] = 1.0
        g[:, 0] = 1e-4 * np.arange(4)
        y = np.zeros(s.n_runs)
        y[np.asarray(s.expanded_to_unique)] = g.ravel()
        r, messages = _analyze(s, y, True, estimator="azzini-rosati")
    assert np.abs(np.asarray(r.S1)).min() > 1e6
    assert len(messages) == 1
    match = POINTS.search(messages[0])
    assert match is not None and int(match.group(1)) == _n_large(r) > 0


@pytest.mark.parametrize("estimator", ["janon-monod", "martinez"])
def test_rounded_bounded_estimators_are_counted(estimator):
    """``S1`` and ``ST`` are bounded in exact arithmetic, but not after rounding.

    In float32 the Janon-Monod ``ST`` of the first design is about -53: A and
    AB_j are nearly constant, and B is not. The rounded values can differ on
    another machine, so the test fixes only that each large one is reported.
    """
    with jax.enable_x64(False):
        for seed in (2, 5):
            s = _design(1024, seed, False)
            Y = (_and(_x(s), 0.99) + 1e-9 * _x(s)[:, 2]).astype(np.float32)
            r, messages = _analyze(s, Y, False, estimator=estimator)
            fields = {name: np.asarray(getattr(r, name))[None] for name in ("S1", "ST")}
            count = int(_expected(s, Y, estimator, np.arange(1024)[None], fields).sum())
            assert count == _n_large(r)
            assert [int(m.group(1)) for m in map(POINTS.search, messages) if m] == [count] * (
                count > 0
            )


def test_count_rule_uses_each_index_own_denominator():
    """A tiny denominator of ``ST`` flags ``ST`` alone, whatever A and B hold."""
    large = jnp.full((1, D), 50.0)
    tiny, wide = jnp.full((1, D), 1e-9), jnp.ones((1, D))
    assert int(count_near_constant(large, large, None, wide[:, 0], wide, tiny)[0]) == D
    assert int(count_near_constant(large, large, None, wide[:, 0], tiny, wide)[0]) == D
    assert int(count_near_constant(large, large, None, tiny[:, 0], wide, wide)[0]) == 0


def test_dropped_groups_and_time_axis():
    """The point check reads the kept groups, at any output rank."""
    with jax.enable_x64(True):
        s = _design(16, 24, False)
        X = _x(s)
        y = _and(X, 0.8) + 1e-3 * X[:, 2]
        Y = np.broadcast_to(y[:, None, None], (len(y), 2, 1)).copy()
        Y[np.argmin(_and(X, 0.8)), 0, 0] = np.nan
        r, messages = _analyze(s, Y, True, on_invalid="drop")
    n_large = int((np.abs(np.stack([r.S1, r.ST])) > 10).sum())
    points = [m for m in map(POINTS.search, messages) if m]
    assert r.S1.shape == (2, 1, D)
    assert [int(m.group(1)) for m in points] == [n_large] and n_large > 0


@pytest.mark.parametrize("n_bootstrap", [0, 200])
def test_no_check_under_skip_indices_and_jit(n_bootstrap):
    with jax.enable_x64(True):
        s = _design(16, 24, False)
        Y = jnp.asarray(_and(_x(s), 0.8) + 1e-3 * _x(s)[:, 2])
        checked, messages = _analyze(s, np.asarray(Y), True, n_bootstrap=n_bootstrap, key=1)
        skipped, none = _analyze(
            s, np.asarray(Y), True, n_bootstrap=n_bootstrap, key=1, on_invalid="skip"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            jaxgsa.sobol.indices(s, Y)
            jax.jit(lambda y: jaxgsa.sobol.indices(s, y))(Y)
    assert len(messages) == 1 and none == []
    for name in ("S1", "ST") + (("S1_conf", "ST_conf") if n_bootstrap else ()):
        np.testing.assert_allclose(
            np.asarray(getattr(checked, name)),
            np.asarray(getattr(skipped, name)),
            rtol=1e-6,
            atol=1e-12,
        )


def test_count_rule():
    """Both conditions are needed. An infinite index counts and a NaN one does not."""
    S1 = jnp.array([[jnp.inf, jnp.nan, 11.0], [11.0, 11.0, 11.0]])
    ST = jnp.array([[-11.0, 9.0, 0.5], [11.0, 11.0, 11.0]])
    pooled = jnp.array([1e-6, 1e-4])
    own = jnp.repeat(pooled[:, None], D, axis=1)
    count = count_near_constant(S1, ST, None, pooled, own, own)
    np.testing.assert_array_equal(np.asarray(count), [3, 0])
