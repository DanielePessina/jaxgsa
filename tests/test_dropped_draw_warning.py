"""One warning when NaN bootstrap draws are left out of a confidence interval.

The shared interval reads its endpoints with ``nanpercentile`` or ``nanstd``,
so a NaN draw is left out and the interval rests on the other draws. Sobol and
VKOGA warned about this. Every other method that can give NaN draws in some
resamples did not: on a rare 0/1 flag at N = 32 (base_n = 16 for kucherenko),
hdmr left out 21 of 150 ``S`` draws, pce 30 of 300 ``ST`` draws, shapley 21 of
150 ``Sh`` draws, dgsm 63 of 600 ``upper_bound`` draws and kucherenko 246 of
600 ``ST`` draws, with no warning. rank (a constant subsample) and morris (a
non-finite output under ``on_invalid="propagate"``) did the same.

The count in the warning is the number of NaN draws in ``result.ci.replicates``,
outside the indices whose draws are all NaN (their interval is NaN, so nothing
is hidden) and, for ``S2``, outside the diagonal and the lower triangle. The
warning runs under every ``on_invalid`` policy, ``"skip"`` included: it reads
the draws, not the outputs.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Callable, Collection, Mapping
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa import JaxgsaWarning
from jaxgsa._core.bootstrap import report_dropped_draws
from jaxgsa.problem import Problem

D = 3
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
DROPPED = re.compile(
    r"^(?P<method>jaxgsa\.\w+\.analyze): (?P<total>\d+) bootstrap draws were NaN and were "
    r"left out of the confidence intervals \((?P<parts>[^)]*)\)\. They come from "
    r"(?P<hit>\d+) of (?P<n>\d+) resamples\. "
)
_THIS_FILE = os.path.abspath(__file__)


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _run(fn: Callable[[], Any]) -> tuple[Any, list[warnings.WarningMessage]]:
    """Call ``fn`` and return its result and the dropped-draw warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    return result, [
        w
        for w in caught
        if issubclass(w.category, JaxgsaWarning) and "bootstrap draws were NaN" in str(w.message)
    ]


def _expected(
    replicates: Mapping[str, Any], pairs: Collection[str] = ()
) -> tuple[dict[str, int], int]:
    """The dropped draws per field and the resamples with one, counted in NumPy."""
    counts: dict[str, int] = {}
    hit: np.ndarray | None = None
    for name, value in replicates.items():
        draws = np.asarray(value)
        nan = np.isnan(draws)
        dropped = nan & ~nan.all(axis=0)
        if name in pairs:
            dropped &= np.triu(np.ones((draws.shape[-1],) * 2, dtype=bool), 1)
        counts[name] = int(dropped.sum())
        rows = dropped.reshape(draws.shape[0], -1).any(axis=1)
        hit = rows if hit is None else hit | rows
    assert hit is not None
    return counts, int(hit.sum())


def _check_one_warning(
    result: Any,
    caught: list[warnings.WarningMessage],
    method: str,
    n_bootstrap: int,
    pairs: Collection[str] = (),
) -> dict[str, int]:
    """Exactly one warning, whose numbers equal the counts in the kept draws."""
    assert result.ci is not None and result.ci.replicates is not None
    counts, n_hit = _expected(result.ci.replicates, pairs)
    assert sum(counts.values()) > 0, counts
    assert len(caught) == 1, [str(w.message) for w in caught]
    match = DROPPED.match(str(caught[0].message))
    assert match is not None, str(caught[0].message)
    assert match["method"] == method
    assert int(match["total"]) == sum(counts.values())
    assert match["parts"] == ", ".join(f"{name}: {c}" for name, c in counts.items())
    assert int(match["hit"]) == n_hit
    assert int(match["n"]) == n_bootstrap
    assert str(caught[0].message).endswith(
        "Each interval uses the draws of its index that are not NaN."
    )
    # The warning points at the caller's analyze() line.
    assert caught[0].filename == _THIS_FILE
    return counts


def _flag_data(x64: bool) -> tuple[jax.Array, jax.Array]:
    """The ticket's data: N = 32, a 0/1 flag with few ones."""
    X = np.random.default_rng(1).uniform(0.0, 1.0, (32, D))
    flag = ((X[:, 0] > 0.8) & (X[:, 1] > 0.8)).astype(np.float64)
    dt = _dtype(x64)
    return jnp.asarray(X.astype(dt)), jnp.asarray(flag.astype(dt))


def _relu_flag(x: jax.Array) -> jax.Array:
    return jnp.maximum(x[0] - 0.8, 0.0) * jnp.maximum(x[1] - 0.8, 0.0)


def _kucherenko_flag(
    x64: bool, subsets: Literal["singletons", "all"] = "singletons"
) -> tuple[Any, jax.Array]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", JaxgsaWarning)  # the independent-problem notice
        design = jaxgsa.kucherenko.sample(UNIT, base_n=16, seed=1, subsets=subsets, verbose=False)
    Xk = np.asarray(design.samples)
    flag = ((Xk[:, 0] > 0.8) & (Xk[:, 1] > 0.8)).astype(_dtype(x64))
    return design, jnp.asarray(flag)


def _boot(analyze: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call an ``analyze`` with a fixed key, the draws kept and no summary."""
    return analyze(*args, key=0, keep_replicates=True, verbose=False, **kwargs)


# (method name in the message, call, n_bootstrap, symmetric fields)
CASES: dict[str, tuple[str, Callable[[bool], Any], int, tuple[str, ...]]] = {
    "hdmr": (
        "jaxgsa.hdmr.analyze",
        lambda x64: _boot(jaxgsa.hdmr.analyze, UNIT, *_flag_data(x64), order=1, n_bootstrap=50),
        50,
        (),
    ),
    "pce": (
        "jaxgsa.pce.analyze",
        lambda x64: _boot(jaxgsa.pce.analyze, UNIT, *_flag_data(x64), n_bootstrap=100),
        100,
        ("S2",),
    ),
    "shapley-pce": (
        "jaxgsa.shapley.analyze",
        lambda x64: _boot(jaxgsa.shapley.analyze, UNIT, *_flag_data(x64), n_bootstrap=50),
        50,
        (),
    ),
    "shapley-hdmr": (
        "jaxgsa.shapley.analyze",
        lambda x64: _boot(
            jaxgsa.shapley.analyze, UNIT, *_flag_data(x64), backend="hdmr", order=1, n_bootstrap=30
        ),
        30,
        (),
    ),
    "dgsm": (
        "jaxgsa.dgsm.analyze",
        lambda x64: _boot(
            jaxgsa.dgsm.analyze, UNIT, _flag_data(x64)[0], fn=_relu_flag, n_bootstrap=200
        ),
        200,
        (),
    ),
    "kucherenko": (
        "jaxgsa.kucherenko.analyze",
        lambda x64: _boot(jaxgsa.kucherenko.analyze, *_kucherenko_flag(x64), n_bootstrap=200),
        200,
        (),
    ),
    "kucherenko-all": (
        "jaxgsa.kucherenko.analyze",
        lambda x64: _boot(
            jaxgsa.kucherenko.analyze, *_kucherenko_flag(x64, "all"), n_bootstrap=100
        ),
        100,
        (),
    ),
    "rank": (
        "jaxgsa.rank.analyze",
        lambda x64: _boot(jaxgsa.rank.analyze, UNIT, *_flag_data(x64), n_bootstrap=200),
        200,
        (),
    ),
}


@X64
@pytest.mark.parametrize("case", list(CASES))
def test_dropped_draws_warn_once_with_their_count(case, x64):
    """The ticket's reproductions: one warning, and its numbers are exact."""
    method, call, n_bootstrap, pairs = CASES[case]
    with jax.enable_x64(x64):
        result, caught = _run(lambda: call(x64))
    _check_one_warning(result, caught, method, n_bootstrap, pairs)


@X64
def test_morris_propagated_nan_trajectory_warns(x64):
    """Morris leaves out the draws of resamples that hold the NaN trajectory."""
    design = jaxgsa.morris.sample(UNIT, 6, seed=1, verbose=False)
    y = np.asarray(design.samples)[:, 0].astype(np.float64)
    y[3] = np.nan
    with jax.enable_x64(x64):
        Y = jnp.asarray(y.astype(_dtype(x64)))
        result, caught = _run(
            lambda: _boot(jaxgsa.morris.analyze, design, Y, n_bootstrap=50, on_invalid="propagate")
        )
    _check_one_warning(result, caught, "jaxgsa.morris.analyze", 50)


@pytest.mark.parametrize("policy", ["raise", "propagate", "drop", "skip"])
@pytest.mark.parametrize("case", ["kucherenko", "dgsm", "rank", "pce"])
def test_the_warning_runs_under_every_policy(case, policy):
    """Decision D6: the count reads only the draws, so "skip" warns too."""
    method, call, n_bootstrap, pairs = CASES[case]

    def with_policy() -> Any:
        if case == "kucherenko":
            return _boot(
                jaxgsa.kucherenko.analyze,
                *_kucherenko_flag(True),
                n_bootstrap=200,
                on_invalid=policy,
            )
        if case == "dgsm":
            X, _ = _flag_data(True)
            return _boot(
                jaxgsa.dgsm.analyze, UNIT, X, fn=_relu_flag, n_bootstrap=200, on_invalid=policy
            )
        fn = jaxgsa.rank.analyze if case == "rank" else jaxgsa.pce.analyze
        return _boot(fn, UNIT, *_flag_data(True), n_bootstrap=n_bootstrap, on_invalid=policy)

    with jax.enable_x64(True):
        reference, _ = _run(lambda: call(True))
        result, caught = _run(with_policy)
    counts = _check_one_warning(result, caught, method, n_bootstrap, pairs)
    # The data is finite, so every policy gives the same draws.
    assert counts == _expected(reference.ci.replicates, pairs)[0]


def _ishigami(n: int, seed: int = 0) -> tuple[jax.Array, jax.Array]:
    X = np.random.default_rng(seed).uniform(-np.pi, np.pi, (n, D))
    Y = np.sin(X[:, 0]) + 7.0 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])
    return jnp.asarray(X), jnp.asarray(Y)


ISHIGAMI = Problem.from_dict({f"x{i + 1}": (-np.pi, np.pi) for i in range(D)})


def _ordinary(analyze: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call an ``analyze`` with 20 draws, a fixed key and no summary."""
    return analyze(*args, key=0, n_bootstrap=20, verbose=False, **kwargs)


def _ordinary_calls() -> dict[str, Callable[[], Any]]:
    X, Y = _ishigami(500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", JaxgsaWarning)
        kdesign = jaxgsa.kucherenko.sample(ISHIGAMI, base_n=128, seed=0, verbose=False)
    Xk = jnp.asarray(kdesign.samples)
    Yk = jnp.sin(Xk[:, 0]) + 7.0 * jnp.sin(Xk[:, 1]) ** 2 + 0.1 * Xk[:, 2] ** 4 * jnp.sin(Xk[:, 0])
    mdesign = jaxgsa.morris.sample(ISHIGAMI, 20, seed=0, verbose=False)
    Xm = jnp.asarray(mdesign.samples)
    Ym = jnp.sin(Xm[:, 0]) + 7.0 * jnp.sin(Xm[:, 1]) ** 2 + 0.1 * Xm[:, 2] ** 4 * jnp.sin(Xm[:, 0])

    def ishigami_fn(x: jax.Array) -> jax.Array:
        return jnp.sin(x[0]) + 7.0 * jnp.sin(x[1]) ** 2 + 0.1 * x[2] ** 4 * jnp.sin(x[0])

    return {
        "hdmr": lambda: _ordinary(jaxgsa.hdmr.analyze, ISHIGAMI, X, Y),
        "pce": lambda: _ordinary(jaxgsa.pce.analyze, ISHIGAMI, X, Y, order=6),
        "shapley": lambda: _ordinary(jaxgsa.shapley.analyze, ISHIGAMI, X, Y, order=6),
        "dgsm": lambda: _ordinary(jaxgsa.dgsm.analyze, ISHIGAMI, X, fn=ishigami_fn),
        "kucherenko": lambda: _ordinary(jaxgsa.kucherenko.analyze, kdesign, Yk),
        "rank": lambda: _ordinary(jaxgsa.rank.analyze, ISHIGAMI, X, Y),
        "morris": lambda: _ordinary(jaxgsa.morris.analyze, mdesign, Ym),
    }


@pytest.mark.parametrize(
    "method", ["hdmr", "pce", "shapley", "dgsm", "kucherenko", "rank", "morris"]
)
def test_ordinary_data_does_not_warn(method):
    """Ishigami, N = 500 (kucherenko base_n = 128, morris 20 trajectories)."""
    with jax.enable_x64(True):
        result, caught = _run(_ordinary_calls()[method])
    assert caught == []
    assert result.ci is not None


# --- the helper on hand-made draws -------------------------------------------


def test_helper_counts_skip_all_nan_indices_and_the_lower_triangle():
    nan = np.nan
    # 4 resamples of 3 indices. Index 2 is NaN in every resample, so its
    # interval is NaN and nothing is hidden: not counted.
    S1 = np.array(
        [[0.1, 0.2, nan], [nan, 0.2, nan], [0.1, nan, nan], [nan, 0.3, nan]], dtype=np.float64
    )
    # Symmetric pairs with a NaN diagonal: resample 1 loses pair (0, 1),
    # stored twice; resample 3 loses pair (1, 2).
    S2 = np.zeros((4, 3, 3))
    S2[:, np.arange(3), np.arange(3)] = nan
    S2[1, 0, 1] = S2[1, 1, 0] = nan
    S2[3, 1, 2] = S2[3, 2, 1] = nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report_dropped_draws(
            "jaxgsa.test.analyze",
            {"S1": jnp.asarray(S1), "S2": jnp.asarray(S2)},
            4,
            cause="Test cause.",
            pairs=("S2",),
        )
    assert len(caught) == 1
    match = DROPPED.match(str(caught[0].message))
    assert match is not None
    assert match["parts"] == "S1: 3, S2: 2"
    assert int(match["total"]) == 5
    # Resamples 1, 2 and 3 each lose a draw; resample 0 loses none.
    assert (int(match["hit"]), int(match["n"])) == (3, 4)
    assert "Test cause. Each interval" in str(caught[0].message)


def test_helper_is_silent_when_nothing_is_dropped():
    finite = jnp.asarray(np.arange(12.0).reshape(4, 3))
    all_nan = jnp.full((4, 3), jnp.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("error", JaxgsaWarning)
        report_dropped_draws("jaxgsa.test.analyze", {"a": finite, "b": all_nan}, 4)
