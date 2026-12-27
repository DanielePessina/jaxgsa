"""Check Sobol estimates against the external exact oracle.

For each design below, the test sends the oracle exactly what jaxgsa's
estimator reads: the unique-row outputs gathered back into the expanded
Saltelli layout (``Y_unique[expanded_to_unique]``), and the expanded inputs.
The oracle checks the Saltelli row pattern of the inputs, refuses the case if
it fails, and computes every estimator in exact rational arithmetic (see
``_exact_oracle``).

jaxgsa runs on the same outputs through every public path: ``analyze``, the
fused ``on_invalid="skip"`` executable, ``indices``, the bootstrap
point-estimate path, and the weighted-moment bootstrap kernels. Each value
must match the oracle in exact arithmetic to ``tol * (1 + |exact|)``, with
``tol`` 1e-12 in float64 and 1e-4 in float32. Martinez must lie within that
of the oracle's interval, and the interval itself must be narrower than
1e-30. Where jaxgsa returns NaN the oracle must return ``null``, and the other
way round.

All designs go to one oracle process, so the whole check is a single test.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _exact_oracle import run_exact_oracle

import jaxgsa
from jaxgsa import JaxgsaWarning
from jaxgsa.benchmarks import ishigami, sobol_g
from jaxgsa.sobol import SobolResult
from jaxgsa.sobol._analyze import _normalize_s2_matrix, _separate_output_values
from jaxgsa.sobol._estimators import moment_form

FIRST_ORDER_ONLY = ("saltelli-jansen", "jansen", "janon-monod", "martinez", "mauntz-kucherenko")
ALL_ESTIMATORS = (*FIRST_ORDER_ONLY, "azzini-rosati")
TOL_FLOAT64 = Fraction(1, 10**12)
TOL_FLOAT32 = Fraction(1, 10**4)
MAX_INTERVAL_WIDTH = Fraction(1, 10**30)


@dataclass(frozen=True)
class Case:
    """One design and model to check.

    Attributes:
        name: Label in failure messages.
        problem: The input problem.
        model: Maps inputs ``(n, D)`` to outputs ``(n,)``, ``(n, K)`` or
            ``(n, T, K)``.
        base_n: Number of base points.
        second_order: Whether the design holds the BA rows.
        seed: Sampler seed, ``None`` for the unscrambled sequence.
        scramble: Whether the Sobol sequence is scrambled.
        slice_chunk_size: Passed to every jaxgsa path.
        x64: Run in float64 (``True``) or float32.
        nan_group: Put a NaN in the A row of this base point and run
            ``on_invalid="drop"``; the oracle then sees the surviving base
            points only.
        bootstrap: Also compare bootstrap draws of the weighted-moment kernels
            and the bootstrap point-estimate path (scalar outputs only).
        warns: Text of the one ``JaxgsaWarning`` jaxgsa must raise on this
            case, or ``None`` when it must raise none.
    """

    name: str
    problem: jaxgsa.Problem
    model: Callable[[jax.Array], jax.Array]
    base_n: int
    second_order: bool
    seed: int | None
    scramble: bool = True
    slice_chunk_size: int | None = None
    x64: bool = True
    nan_group: int | None = None
    bootstrap: bool = False
    warns: str | None = None


def _ishigami_pair(X: jax.Array) -> jax.Array:
    """Two Ishigami outputs, shape ``(n, 2)``: a (K,) output slice axis."""
    return jnp.stack([ishigami.evaluate(X, 7.0, 0.1), ishigami.evaluate(X, 5.0, 0.2)], axis=1)


def _ishigami_grid(X: jax.Array) -> jax.Array:
    """Four Ishigami outputs, shape ``(n, 2, 2)``: a (T, K) output layout."""
    return jnp.stack(
        [
            jnp.stack([ishigami.evaluate(X, 7.0, 0.1), ishigami.evaluate(X, 5.0, 0.2)], axis=1),
            jnp.stack([ishigami.evaluate(X, 7.0, 0.05), ishigami.evaluate(X, 3.0, 0.1)], axis=1),
        ],
        axis=1,
    )


def _ishigami_three(X: jax.Array) -> jax.Array:
    """Three Ishigami outputs, shape ``(n, 3, 1)``: T * K = 3 slices."""
    return jnp.stack(
        [
            ishigami.evaluate(X, 7.0, 0.1),
            ishigami.evaluate(X, 5.0, 0.2),
            ishigami.evaluate(X, 3.0),
        ],
        axis=1,
    )[:, :, None]


def _constant(X: jax.Array) -> jax.Array:
    """The same output, 0.1, for every input row."""
    return jnp.full(X.shape[0], 0.1, dtype=X.dtype)


def _joint_failure(X: jax.Array) -> jax.Array:
    """A 0/1 failure flag: 1 where x1 > 0.8 and x2 > 0.8, else 0."""
    return ((X[:, 0] > 0.8) & (X[:, 1] > 0.8)).astype(X.dtype)


UNIT_CUBE = jaxgsa.Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)})


CASES = (
    Case("ishigami-2nd", ishigami.PROBLEM, ishigami.evaluate, 32, True, 0, bootstrap=True),
    Case("ishigami-1st", ishigami.PROBLEM, ishigami.evaluate, 32, False, 1, bootstrap=True),
    Case("sobol-g-2nd", sobol_g.PROBLEM, sobol_g.evaluate, 16, True, 2),
    Case("ishigami-K2", ishigami.PROBLEM, _ishigami_pair, 16, True, 3),
    Case("ishigami-K2-chunked", ishigami.PROBLEM, _ishigami_pair, 16, True, 4, slice_chunk_size=1),
    Case("ishigami-TK", ishigami.PROBLEM, _ishigami_grid, 16, False, 5),
    # Unscrambled: base points 0 and 1 have A == B, so their groups share rows
    # and expanded_to_unique is not the identity.
    Case(
        "ishigami-unscrambled", ishigami.PROBLEM, ishigami.evaluate, 16, True, None, scramble=False
    ),
    # 80 expanded rows: the mean of 80 copies of 0.1 is not 0.1 in floating point.
    Case("constant", ishigami.PROBLEM, _constant, 16, False, 6, warns="zero variance"),
    Case("ishigami-2nd-float32", ishigami.PROBLEM, ishigami.evaluate, 32, True, 7, x64=False),
    Case(
        "ishigami-drop",
        ishigami.PROBLEM,
        ishigami.evaluate,
        16,
        True,
        8,
        nan_group=5,
        warns="dropped 1 of 16 Saltelli groups",
    ),
    # Three slices in chunks of two: the second chunk carries a padded vmap lane.
    Case("ishigami-T3-chunk2", ishigami.PROBLEM, _ishigami_three, 16, True, 9, slice_chunk_size=2),
    # Every A and B output is 0 and one AB row is 1, so the pooled variance of
    # A and B is exactly 0 while the outputs are not constant. jaxgsa used to
    # return a Jansen ST of 8.2e32 (float64) and 1.1e16 (float32) here, a
    # Martinez ST of 1 and a Janon-Monod S1 of 1. The bootstrap draws include
    # resamples with other exact zeros, for Janon-Monod and Martinez too.
    Case(
        "flag-1st",
        UNIT_CUBE,
        _joint_failure,
        16,
        False,
        24,
        bootstrap=True,
        warns="S1 or ST is NaN",
    ),
    Case(
        "flag-1st-float32",
        UNIT_CUBE,
        _joint_failure,
        16,
        False,
        24,
        x64=False,
        bootstrap=True,
        warns="S1 or ST is NaN",
    ),
    Case(
        "flag-2nd-float32",
        UNIT_CUBE,
        _joint_failure,
        16,
        True,
        24,
        x64=False,
        bootstrap=True,
        warns="S1 or ST is NaN",
    ),
)


def _bootstrap_vectors(base_n: int) -> list[list[int]]:
    """Two resamples of the base points: every point once, and a fixed draw with repeats."""
    known = np.random.default_rng(20261215).integers(0, base_n, size=base_n)
    assert len(set(known.tolist())) < base_n
    return [list(range(base_n)), [int(i) for i in known]]


def _moment_form_draws(
    Y_expanded: np.ndarray, D: int, second_order: bool, estimator: str, vectors: list[list[int]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Bootstrap draws of jaxgsa's weighted-moment kernels for given resamples.

    Mirrors ``jaxgsa.sobol._bootstrap._resample_kernel`` for one output slice,
    with the resample counts built from known index vectors instead of keys:
    standardize and split (the seam the bootstrap path uses), weight the
    features by the counts, finalize, and symmetrize S2 with a NaN
    diagonal as ``analyze`` reports draws.

    Args:
        Y_expanded: Expanded outputs of one slice, shape ``(N * step,)``.
        D: Number of inputs.
        second_order: Whether the design holds the BA rows.
        estimator: jaxgsa estimator name.
        vectors: Index vectors into the ``N`` base points, ``N`` entries each.

    Returns:
        ``(S1, ST, S2)`` of shapes ``(R, D)``, ``(R, D)`` and ``(R, D, D)``
        (``None`` without second order), one row per vector.
    """
    A, AB, BA, B = _separate_output_values(jnp.asarray(Y_expanded), D, second_order)
    base_n = A.shape[0]
    counts = jnp.asarray(
        np.stack([np.bincount(idx, minlength=base_n) for idx in vectors]), dtype=A.dtype
    )
    features, finalize = moment_form(estimator, second_order, D)
    highest = jax.lax.Precision.HIGHEST
    sums = jnp.einsum("rn,np->rp", counts, features(A, AB, B, BA), precision=highest)
    cross = None
    if second_order:
        assert BA is not None
        cross = jnp.einsum("rn,nj,nk->rjk", counts, BA, AB, precision=highest)
    S1, ST, S2 = finalize(sums, cross, base_n)
    S2_out = None if S2 is None else np.asarray(_normalize_s2_matrix(S2))
    return np.asarray(S1), np.asarray(ST), S2_out


def _leaves(want: Any, martinez: bool) -> list[Any]:
    """Flatten the oracle's nested lists to their entries, in row-major order.

    Args:
        want: A ``Fraction``, ``None``, or nested lists of them; for Martinez the
            entries are ``[lo, hi]`` pairs instead of ``Fraction`` values.
        martinez: Whether entries are intervals.

    Returns:
        The entries: ``Fraction`` or ``None``, or for Martinez ``(lo, hi)`` or
        ``None``.
    """
    if want is None or isinstance(want, Fraction):
        return [want]
    if martinez and len(want) == 2 and all(isinstance(v, Fraction) for v in want):
        return [tuple(want)]
    return [leaf for item in want for leaf in _leaves(item, martinez)]


def _check(
    label: str,
    got: Any,
    want: Any,
    *,
    martinez: bool,
    tol: Fraction,
    failures: list[str],
) -> None:
    """Compare jaxgsa values with the oracle in exact arithmetic.

    Args:
        label: Prefix for failure messages.
        got: jaxgsa's values, any shape.
        want: The oracle's values with the same shape: ``Fraction`` or
            ``None`` (``null``); for Martinez ``[lo, hi]`` or ``None``.
        martinez: Whether ``want`` holds intervals.
        tol: Relative tolerance, applied as ``tol * (1 + |exact|)``.
        failures: Collects one message per mismatch.
    """
    values = np.asarray(got, dtype=np.float64).ravel()
    entries = _leaves(want, martinez)
    if len(entries) != values.size:
        failures.append(f"{label}: {values.size} values, oracle has {len(entries)}")
        return
    for pos, (x, w) in enumerate(zip(values.tolist(), entries, strict=True)):
        if w is None or np.isnan(x):
            if not (w is None and np.isnan(x)):
                failures.append(f"{label}[{pos}]: jaxgsa {x}, oracle {w}")
            continue
        value = Fraction(x)
        if martinez:
            lo, hi = w
            if hi - lo > MAX_INTERVAL_WIDTH * (1 + abs(lo)):
                failures.append(f"{label}[{pos}]: oracle interval too wide, {float(hi - lo)}")
            if value < lo - tol * (1 + abs(lo)) or value > hi + tol * (1 + abs(hi)):
                failures.append(f"{label}[{pos}]: jaxgsa {x} outside [{float(lo)}, {float(hi)}]")
        elif abs(value - w) > tol * (1 + abs(w)):
            failures.append(f"{label}[{pos}]: jaxgsa {x}, oracle {float(w)}")


def _run_case(case: Case) -> tuple[list[dict[str, Any]], dict[tuple[str, str], Any], int, int]:
    """Run jaxgsa on one case and build the oracle input for each output slice.

    Returns:
        The oracle cases (one per slice), jaxgsa's results keyed by
        ``(estimator, path)``, the slice count and ``D``.
    """
    samples = jaxgsa.sobol.sample(
        case.problem,
        base_n=case.base_n,
        calc_second_order=case.second_order,
        scramble=case.scramble,
        seed=case.seed,
        verbose=False,
    )
    D = samples.n_params
    N = samples.base_n
    step = 2 * D + 2 if case.second_order else D + 2
    dtype = jnp.float64 if case.x64 else jnp.float32
    e2u = np.asarray(samples.expanded_to_unique)
    if not case.scramble:
        assert not np.array_equal(e2u, np.arange(e2u.size)), "design has no repeated row"
    X_unique = np.asarray(samples.samples)
    X_expanded = X_unique[e2u]
    Y_unique = np.array(case.model(jnp.asarray(X_unique, dtype=dtype)))
    assert Y_unique.dtype == np.dtype(dtype)
    # What jaxgsa's estimator reads. It must be the model's output on the
    # expanded inputs the oracle checks the layout of.
    Y_seen = Y_unique[e2u]
    rtol = 1e-12 if case.x64 else 1e-6
    np.testing.assert_allclose(
        Y_seen,
        np.asarray(case.model(jnp.asarray(X_expanded, dtype=dtype))),
        rtol=rtol,
        atol=rtol,
    )

    on_invalid = "raise"
    keep = np.ones(N, dtype=bool)
    if case.nan_group is not None:
        assert np.array_equal(e2u, np.arange(e2u.size)), "drop case needs distinct rows"
        Y_unique.reshape(N, step, -1)[case.nan_group, 0] = np.nan
        keep[case.nan_group] = False
        on_invalid = "drop"
    Y_oracle = Y_seen.reshape(N, step, -1)[keep].reshape(-1, *Y_seen.shape[1:])
    X_oracle = X_expanded.reshape(N, step, D)[keep].reshape(-1, D)
    slices = Y_oracle.reshape(Y_oracle.shape[0], -1)

    estimators = ALL_ESTIMATORS if case.second_order else FIRST_ORDER_ONLY
    vectors = _bootstrap_vectors(N) if case.bootstrap else []
    oracle_cases = [
        {
            "Y": slices[:, s],
            "X": X_oracle,
            "D": D,
            "N": int(keep.sum()),
            "second_order": case.second_order,
            "estimators": estimators,
            "bootstrap": vectors,
        }
        for s in range(slices.shape[1])
    ]

    Y = jnp.asarray(Y_unique)
    results: dict[tuple[str, str], Any] = {}
    chunk = case.slice_chunk_size
    for est in estimators:
        results[(est, "analyze")] = jaxgsa.sobol.analyze(
            samples, Y, estimator=est, on_invalid=on_invalid, verbose=False, slice_chunk_size=chunk
        )
        if case.nan_group is not None:
            continue
        # on_invalid="skip" takes the fused standardize-and-estimate executable
        # for a scalar output; indices() is the plain-array API.
        results[(est, "analyze-skip")] = jaxgsa.sobol.analyze(
            samples, Y, estimator=est, on_invalid="skip", verbose=False, slice_chunk_size=chunk
        )
        results[(est, "indices")] = jaxgsa.sobol.indices(
            samples, Y, estimator=est, slice_chunk_size=chunk
        )
        if case.bootstrap:
            results[(est, "analyze-bootstrap")] = jaxgsa.sobol.analyze(
                samples,
                Y,
                estimator=est,
                n_bootstrap=2,
                key=0,
                verbose=False,
                slice_chunk_size=chunk,
            )
            results[(est, "moment-form")] = _moment_form_draws(
                Y_seen, D, case.second_order, est, vectors
            )
    return oracle_cases, results, slices.shape[1], D


@pytest.mark.skipif(
    "JAXGSA_ORACLE" not in os.environ and os.environ.get("JAXGSA_REQUIRE_ORACLE") != "1",
    reason="needs JAXGSA_ORACLE, the path of a runner that is not in this repository",
)
def test_sobol_estimators_match_the_exact_oracle() -> None:
    """Every estimator, on every design, output slice and path, matches the oracle."""
    oracle_cases: list[dict[str, Any]] = []
    runs = []
    for case in CASES:
        with jax.enable_x64(case.x64), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cases, results, n_slices, D = _run_case(case)
        messages = [str(w.message) for w in caught if issubclass(w.category, JaxgsaWarning)]
        if case.warns is None:
            assert not messages, (case.name, messages)
        else:
            assert messages, (case.name, "expected a warning")
            assert all(case.warns in m for m in messages), (case.name, messages)
        oracle_cases.extend(cases)
        runs.append((case, results, n_slices, D))

    oracle = iter(run_exact_oracle(oracle_cases))
    failures: list[str] = []
    for case, results, n_slices, D in runs:
        tol = TOL_FLOAT64 if case.x64 else TOL_FLOAT32
        refs = [next(oracle) for _ in range(n_slices)]
        for ref in refs:
            assert ref["layout_ok"] is True, case.name
            assert ref["spread_zero"] is (case.model is _constant), case.name
        for (est, path), result in results.items():
            martinez = est == "martinez"
            if path == "moment-form":
                S1, ST, S2 = result
                for r in range(S1.shape[0]):
                    draw = refs[0]["bootstrap"][r][est]
                    label = f"{case.name} {est} draw {r} via {path}"
                    _check(
                        f"{label} S1",
                        S1[r],
                        draw["S1"],
                        martinez=martinez,
                        tol=tol,
                        failures=failures,
                    )
                    _check(
                        f"{label} ST",
                        ST[r],
                        draw["ST"],
                        martinez=martinez,
                        tol=tol,
                        failures=failures,
                    )
                    assert (S2 is None) == (not case.second_order), (case.name, est, path)
                    if S2 is not None:
                        _check(
                            f"{label} S2",
                            S2[r],
                            draw["S2"],
                            martinez=martinez,
                            tol=tol,
                            failures=failures,
                        )
                continue
            if path != "indices":
                assert isinstance(result, SobolResult)
            assert (result.S2 is None) == (not case.second_order), (case.name, est, path)
            S1 = np.asarray(result.S1).reshape(n_slices, D)
            ST = np.asarray(result.ST).reshape(n_slices, D)
            S2 = None if result.S2 is None else np.asarray(result.S2).reshape(n_slices, D, D)
            for s, ref in enumerate(refs):
                exact = ref["estimators"][est]
                label = f"{case.name} slice {s} {est} via {path}"
                _check(
                    f"{label} S1",
                    S1[s],
                    exact["S1"],
                    martinez=martinez,
                    tol=tol,
                    failures=failures,
                )
                _check(
                    f"{label} ST",
                    ST[s],
                    exact["ST"],
                    martinez=martinez,
                    tol=tol,
                    failures=failures,
                )
                if S2 is not None:
                    _check(
                        f"{label} S2",
                        S2[s],
                        exact["S2"],
                        martinez=martinez,
                        tol=tol,
                        failures=failures,
                    )
                if case.model is _constant:
                    assert all(v is None for v in exact["S1"] + exact["ST"]), (case.name, est)
    assert not failures, f"{len(failures)} mismatches:\n" + "\n".join(failures[:200])
