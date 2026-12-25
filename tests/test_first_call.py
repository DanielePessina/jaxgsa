"""The compiled forms that shorten a first call give the values of the plain forms."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats

import jaxgsa
from jaxgsa import hdmr
from jaxgsa._core.bootstrap import ci_array
from jaxgsa._core.fit_quality import all_finite
from jaxgsa.hdmr._engine import _f_ppf


def _data(dtype="float32", K=2, N=500, D=4):
    rng = np.random.default_rng(0)
    X = rng.random((N, D))
    Y = np.sin(3 * X[:, :1]) * np.arange(1, K + 1) + X[:, 1:2] * X[:, 2:3]
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(D)})
    return problem, jnp.asarray(X, dtype), jnp.asarray(Y, dtype)


def _compiled(call):
    """Return the names of the programs ``call`` compiles."""
    names = []

    def listen(event, _, **kwargs):
        if event.endswith("backend_compile_duration"):
            names.append(str(kwargs.get("fun_name")))

    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        call()
    finally:
        jax.monitoring.unregister_event_duration_listener(listen)
    return names


def test_a_repeated_hdmr_call_compiles_nothing_large_again():
    """A new ridge, sample size or problem must not compile the solve again."""
    problem, X, Y = _data()

    def fit(problem=problem, X=X, Y=Y, **options):
        return lambda: hdmr.analyze(problem, X, Y, verbose=False, **options)

    jax.clear_caches()
    # One operation at a time, this was 122 programs.
    assert len(_compiled(fit())) < 40
    assert _compiled(fit()) == []
    wider = jaxgsa.Problem.from_dict({f"x{i}": (-0.5, 1.5) for i in range(4)})
    assert _compiled(fit(problem=wider)) == []
    solves = ("_projected_pair_system", "_first_order_system", "_fold_projection")
    # The first ridge above the default compiles the check of its loss, once.
    names = _compiled(fit(ridge=1e-4))
    assert len(names) < 7  # one at a time, the steps of the check were 10 programs
    assert not any(solve in " ".join(names) for solve in solves)
    # The ridge is a constant of the two first-order and pair solvers only.
    assert len(_compiled(fit(ridge=1e-3))) <= 2
    names = " ".join(_compiled(fit(X=X[:450], Y=Y[:450])))
    assert "step" in names  # it depends on the number of rows
    for solve in ("backfit", *solves):
        assert solve not in names


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize(
    "method, most", [("sobol", 1), ("morris", 3), ("rank", 3), ("pawn", 3), ("borgonovo", 8)]
)
def test_a_small_bootstrap_compiles_few_programs(method, most, verbose):
    """Each program costs 8 ms or more, so this was most of a first call on small data.

    Sobol compiled 42 programs, and the others 25 to 32.
    """
    problem, X, _ = _data()
    module = getattr(jaxgsa, method)
    design = {
        "sobol": lambda: module.sample(problem, n_samples=640, seed=0, verbose=False),
        "morris": lambda: module.sample(problem, 40, seed=0, verbose=False),
    }.get(method, lambda: None)()
    points = X if design is None else design.samples
    Y = jnp.asarray(np.sin(3 * points[:, 0]) + points[:, 1] * points[:, 2], X.dtype)
    head = (problem, X) if design is None else (design,)

    def run(key):
        return lambda: module.analyze(*head, Y, n_bootstrap=20, key=key, verbose=verbose)

    jax.clear_caches()
    names = _compiled(run(0))
    assert len(names) <= most, names
    assert _compiled(run(1)) == []


def test_a_new_confidence_level_compiles_nothing():
    problem, X, Y = _data()

    def run(level):
        return lambda: jaxgsa.pce.analyze(
            problem, X, Y, n_bootstrap=5, key=0, conf_level=level, verbose=False
        )

    run(0.95)()
    assert _compiled(run(0.8)) == []


@pytest.mark.parametrize("d1, d2", [(5.0, 495.0), (25.0, 26.0), (125.0, 2.0)])
def test_the_f_quantile(d1, d2):
    assert _f_ppf(0.95, d1, d2) == pytest.approx(scipy.stats.f.ppf(0.95, d1, d2), rel=1e-9)


@pytest.mark.parametrize("method", ["quantile", "gaussian"])
def test_the_interval_array(method):
    draws = np.random.default_rng(0).normal(size=(50, 3))
    draws[4, 1] = np.nan
    if method == "quantile":
        want = np.nanpercentile(draws, [5.0, 95.0], axis=0)
    else:
        half = scipy.stats.norm.ppf(0.95) * np.nanstd(draws, axis=0, ddof=1)
        want = np.stack([-half, half])
    got = ci_array(jnp.zeros(3), jnp.asarray(draws), conf_level=0.9, ci_method=method)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_all_finite():
    good, bad = jnp.ones((3, 2)), jnp.ones(4).at[2].set(jnp.inf)
    assert bool(all_finite(good, good[0]))
    assert not bool(all_finite(good, bad))
