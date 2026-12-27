"""Tests for PAWN sensitivity analysis."""

from __future__ import annotations

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _fixtures_givendata import BOOT, invalid_sample
from scipy import stats

import jaxgsa.pawn as pawn
from jaxgsa import JaxgsaWarning
from jaxgsa.benchmarks import ishigami
from jaxgsa.pawn import analyze, indices
from jaxgsa.pawn._analyze import _count_cumsum, _ks_from_sorted
from jaxgsa.problem import InputSpecValue, Problem
from jaxgsa.sampling import monte_carlo


class TestPAWNBasic:
    def test_plain_result_properties(self, pawn_ishigami):
        """Indices lie in [0, 1], and x1 and x2 outrank the weak x3."""
        pawn = np.asarray(pawn_ishigami.pawn)
        assert np.all(pawn >= 0.0) and np.all(pawn <= 1.0)
        assert pawn[0] > pawn[2], "x1 should be more important than x3"
        assert pawn[1] > pawn[2], "x2 should be more important than x3"

    @pytest.mark.parametrize("statistic", ["median", "max"])
    def test_closed_form_for_a_single_active_input(self, statistic):
        """Tier T0 (closed form): ``Y = x1`` has a known KS distance per bin.

        With ``n_classes = b`` equal-width bins of a uniform ``x1``, the
        conditional law of ``Y`` in bin ``i`` is uniform on ``[i/b, (i+1)/b]``.
        Its KS distance from the unconditional uniform law is
        ``max(i/b, 1 - (i+1)/b)``. The ``"max"`` statistic is the largest of
        these, ``1 - 1/b``, and ``"median"`` is their median. The unused
        ``x2`` has conditional laws equal to the unconditional one, so its
        index is small, and only finite-sample noise lifts it above 0.

        At ``N = 2048`` and ``b = 8`` each bin holds about 256 samples. Five
        seeds measured a spread of 0.01 on ``x1`` (the tolerance below is
        three times that) and at most 0.07 on ``x2`` (the bound is twice that).
        """
        b = 8
        X = jnp.asarray(monte_carlo(ishigami.PROBLEM, n_samples=2048, seed=0))
        result = analyze(
            ishigami.PROBLEM, X, X[:, 0], n_classes=b, statistic=statistic, verbose=False
        )
        bin_ks = np.maximum(np.arange(b) / b, 1.0 - (np.arange(b) + 1) / b)
        target = 1.0 - 1.0 / b if statistic == "max" else float(np.median(bin_ks))
        pawn = np.asarray(result.pawn)
        assert pawn[0] == pytest.approx(target, abs=0.03)
        assert pawn[1] < 0.15
        assert pawn[2] < 0.15

    def test_slice_chunk_size_invariance(self, given_ishigami_xy):
        """Tier T4 (internal consistency): chunking changes no index.

        ``slice_chunk_size`` splits the flattened ``T*K`` output columns into
        separate kernel calls. Every column is independent of every other, so
        the chunked result must equal the unchunked one exactly, not merely
        to a tolerance. The bootstrap intervals are compared too: they run
        through the same loop, once per resample.

        The test is not vacuous. The output has ``T*K == 6`` columns and the
        chunk size is 4, so the loop runs twice and the second chunk is a
        short one. Both asserts below state that, and they fail if a future
        edit shrinks the output or raises the chunk size past it.
        """
        X, Y = given_ishigami_xy
        X = X[:500]
        Y = Y[:500]
        # (N, T, K) with T = 3, K = 2, so six flattened output columns.
        Y_3d = jnp.stack(
            [
                jnp.stack([Y, 2.0 * Y], axis=-1),
                jnp.stack([jnp.sin(Y), Y**2], axis=-1),
                jnp.stack([-Y, jnp.cos(Y)], axis=-1),
            ],
            axis=1,
        )
        total = Y_3d.shape[1] * Y_3d.shape[2]
        chunk = 4
        assert total > chunk, "chunk must be smaller than T*K or nothing is split"
        assert total % chunk != 0, "an uneven split exercises the short trailing chunk"

        full = analyze(
            ishigami.PROBLEM, X, Y_3d, n_bootstrap=8, conf_level=0.9, key=jax.random.key(3)
        )
        chunked = analyze(
            ishigami.PROBLEM,
            X,
            Y_3d,
            n_bootstrap=8,
            conf_level=0.9,
            key=jax.random.key(3),
            slice_chunk_size=chunk,
        )

        assert full.pawn.shape == (3, 2, 3)
        assert full.pawn_conf is not None
        assert chunked.pawn_conf is not None
        np.testing.assert_allclose(chunked.pawn, full.pawn, atol=1e-7)
        np.testing.assert_allclose(chunked.pawn_conf, full.pawn_conf, atol=1e-7)
        assert chunked.problem is full.problem


class TestPAWNBootstrap:
    def test_bootstrap_without_a_key_raises(self, given_ishigami_xy):
        """Tier T4. A bootstrap needs a key, and an int seed is not one."""
        X, Y = given_ishigami_xy
        with pytest.raises(ValueError, match="key is required"):
            analyze(ishigami.PROBLEM, X, Y, n_bootstrap=BOOT)

    def test_the_key_decides_the_interval(self, given_ishigami_xy, pawn_ishigami_boot):
        """Tier T4. Determinism is a property of the key, not of a seed.

        The same key gives the same interval and a different key draws a
        different resample. The point estimate reads no key at all.
        """
        X, Y = given_ishigami_xy
        same = analyze(ishigami.PROBLEM, X, Y, n_bootstrap=BOOT, key=jax.random.key(0))
        other = analyze(ishigami.PROBLEM, X, Y, n_bootstrap=BOOT, key=jax.random.key(12))
        assert pawn_ishigami_boot.pawn_conf is not None
        assert same.pawn_conf is not None and other.pawn_conf is not None
        np.testing.assert_array_equal(
            np.asarray(same.pawn_conf), np.asarray(pawn_ishigami_boot.pawn_conf)
        )
        assert not np.array_equal(np.asarray(other.pawn_conf), np.asarray(same.pawn_conf))
        np.testing.assert_array_equal(np.asarray(other.pawn), np.asarray(same.pawn))


class TestPAWNTiedOutputs:
    """Tied outputs still produce a bounded PAWN index."""

    def test_discrete_output_is_finite_and_bounded(self):
        rng = np.random.default_rng(0)
        D, N, n_classes = 3, 400, 8
        problem = Problem(
            names=("a", "b", "c"),
            bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
        )
        X = rng.uniform(0.0, 1.0, size=(N, D))
        # Heavily quantized output with many tied values.
        y = np.round((2 * X[:, 0] + X[:, 1] - 0.5 * X[:, 2]) * 4) / 4

        got = np.asarray(
            analyze(problem, jnp.asarray(X), jnp.asarray(y), n_classes=n_classes).pawn
        )
        assert np.all(np.isfinite(got))
        assert np.all(got >= 0.0) and np.all(got <= 1.0)

    def test_constant_output_zero_ks(self):
        """All-equal Y => conditional == unconditional => KS is 0."""
        problem = Problem(names=("a",), bounds=((0.0, 1.0),))
        X = np.linspace(0.0, 1.0, 100).reshape(-1, 1)
        y = np.full(100, 3.0)
        result = analyze(problem, jnp.asarray(X), jnp.asarray(y), n_classes=5)
        np.testing.assert_allclose(np.asarray(result.pawn), 0.0, atol=1e-6)


class TestPAWNOutOfBounds:
    def test_out_of_range_gets_sentinel(self):
        """Samples outside [0, 1] are excluded (sentinel -1), not clamped."""
        from jaxgsa.pawn._analyze import _equal_width_bins

        X = jnp.asarray([[-0.5], [0.0], [0.4], [1.0], [1.5], [jnp.nan]])
        idx = np.asarray(_equal_width_bins(X, 4)).ravel()
        assert idx[0] == -1  # below 0 -> excluded
        assert idx[4] == -1  # above 1 -> excluded
        assert idx[1] == 0  # exactly 0.0 -> first bin
        assert idx[3] == 3  # exactly 1.0 -> last bin
        assert idx[5] == -1  # NaN -> excluded, not folded into a bin

    def test_lattice_value_on_an_edge_maps_to_the_upper_bin(self):
        """A value of exactly ``k / M`` lands in bin ``k`` for every ``k``.

        ``linspace(0, 1, M + 1)`` puts some interior edges one ulp above
        ``k / M`` (``M = 10``, ``k = 3`` among them), which sent such a
        value to bin ``k - 1``.
        """
        from jaxgsa.pawn._analyze import _equal_width_bins

        for M in (4, 5, 10, 61):
            X = jnp.asarray(np.arange(M + 1) / M)[:, None]
            idx = np.asarray(_equal_width_bins(X, M)).ravel()
            np.testing.assert_array_equal(idx, np.minimum(np.arange(M + 1), M - 1))

    def test_whole_number_inputs_on_class_edges_in_float64(self):
        """Whole-number samples on ``(0, w)`` reach the upper class for every width.

        The reciprocal-width unit map can land one ulp below an edge that the
        quotient reaches exactly. Including both bounds in the inputs checks
        that a sample on the lower bound stays in the first class and one on
        the upper bound stays in the last.
        """
        from jaxgsa.pawn._analyze import _bin_indices

        with jax.enable_x64(True):
            for width in (1, 35, 55, 107, 196):
                problem = Problem.from_dict({"x": (0.0, float(width))})
                X = jnp.asarray(np.arange(width + 1, dtype=np.float64)[:, None])
                bins = np.asarray(_bin_indices(problem, X, 10)[0])[:, 0]
                want = np.minimum(np.arange(width + 1) * 10 // width, 9)
                np.testing.assert_array_equal(bins, want, err_msg=f"width {width}")


class TestPAWNEmptyBinWarning:
    def test_warns_once_not_per_bootstrap(self):
        """The empty-bin warning fires once, not once per bootstrap resample."""
        import warnings as _warnings

        problem = Problem(names=("a",), bounds=((0.0, 1.0),))
        # N < n_classes with spread inputs => every bin has < 2 samples.
        X = np.linspace(0.02, 0.98, 8).reshape(-1, 1)
        y = np.arange(8, dtype=float)
        with _warnings.catch_warnings(record=True) as rec:
            _warnings.simplefilter("always")
            analyze(
                problem,
                jnp.asarray(X),
                jnp.asarray(y),
                n_classes=20,
                n_bootstrap=5,
                key=jax.random.key(0),
            )
        msgs = [r for r in rec if "all bins empty" in str(r.message)]
        assert len(msgs) == 1


class TestPAWNInvalidInput:
    """T4 (behaviour): the policy-specific part of ``on_invalid`` for PAWN.

    The raise, propagate and drop cases shared by all given-data methods live
    in ``test_given_data_on_invalid.py``.
    """

    def test_a_non_finite_x_is_no_longer_swallowed_by_the_bin_sentinel(self):
        """T4: the silent -1 path is unreachable from analyze().

        ``_equal_width_bins`` still maps a non-finite value to the
        out-of-range sentinel, and out-of-range inputs are a separate,
        legitimate concern. What changed is that ``analyze`` never lets a
        non-finite value get that far: every policy reports it first, so no
        sample leaves the conditional sets in silence. The old behaviour was
        to return an index with no warning and a smaller effective sample.
        """
        problem, X, Y = invalid_sample()
        X = X.at[5, 0].set(jnp.nan)

        with pytest.raises(ValueError, match="non-finite"):
            analyze(problem, X, Y)

        with pytest.warns(JaxgsaWarning):
            result = analyze(problem, X, Y, on_invalid="propagate")
        assert result.invalid.unit_indices == (5,)

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("ci_method", ["quantile", "gaussian"])
    def test_a_propagated_non_finite_output_gives_nan_there_only(self, ci_method, value):
        """T4: a NaN or infinity in one output makes its indices and draws NaN.

        The kernel sorts the NaN rows last in an order that depends on the row
        order, so before this rule two orders of the same rows gave two
        different finite indices. The other output keeps its values.
        """
        problem, X, Y = invalid_sample()
        clean = jnp.stack([Y, Y * Y], axis=1)
        bad = clean.at[:40, 0].set(value)
        kwargs: dict[str, Any] = dict(
            n_bootstrap=20,
            key=jax.random.key(0),
            ci_method=ci_method,
            keep_replicates=True,
            verbose=False,
        )
        expected = analyze(problem, X, clean, **kwargs)
        with pytest.warns(JaxgsaWarning, match="reaches the indices"):
            got = analyze(problem, X, bad, on_invalid="propagate", **kwargs)

        for a, b in (
            (got.pawn, expected.pawn),
            (got.pawn_conf, expected.pawn_conf),
            (got.ci.replicates["pawn"], expected.ci.replicates["pawn"]),
        ):
            assert np.all(np.isnan(a[..., 0, :]))
            np.testing.assert_allclose(a[..., 1, :], b[..., 1, :], atol=1e-6)


class TestPureCore:
    """The transformable core ``pawn.indices``.

    Tier T4 throughout (internal consistency and transformability). The
    statistic's bounded behavior is checked on package-owned data above, and
    ``indices`` runs the same kernel ``analyze`` runs.
    """

    @pytest.mark.parametrize("statistic", ["median", "max", "mean"])
    def test_matches_analyze_for_every_statistic(self, given_ishigami_xy, statistic):
        """T4: the aggregation choice is a Python branch, shared by both paths."""
        X, Y = given_ishigami_xy
        kwargs: dict[str, Any] = {"n_classes": 8, "statistic": statistic}

        result = analyze(ishigami.PROBLEM, X, Y, **kwargs)
        (pawn,) = indices(ishigami.PROBLEM, X, Y, **kwargs)

        np.testing.assert_array_equal(np.asarray(pawn), np.asarray(result.pawn))

    def test_matches_analyze_with_a_categorical_parameter(self):
        """T4: the traced level-code path bins a categorical column as ``analyze`` does."""
        problem = Problem.from_dict(
            {
                "a": {"dist": "categorical", "probs": [0.4, 0.6]},
                "b": (0.0, 1.0),
            }
        )
        X = jnp.asarray(monte_carlo(problem, n_samples=1000, seed=4))
        Y = 2.0 * X[:, 0] + X[:, 1]

        result = analyze(problem, X, Y, n_classes=5)
        (pawn,) = indices(problem, X, Y, n_classes=5)

        np.testing.assert_array_equal(np.asarray(pawn), np.asarray(result.pawn))

    def test_is_vmappable(self, given_ishigami_xy):
        """T4: ``vmap`` maps ``indices`` over a batch of output vectors."""
        X, base = given_ishigami_xy
        batch = jnp.stack([base, X[:, 0], X[:, 1] ** 2])

        (pawn_batch,) = jax.vmap(
            lambda outputs: indices(ishigami.PROBLEM, X, outputs, n_classes=8)
        )(batch)

        assert pawn_batch.shape == (3, 3)
        for row, outputs in enumerate(batch):
            (pawn,) = indices(ishigami.PROBLEM, X, outputs, n_classes=8)
            np.testing.assert_allclose(
                np.asarray(pawn_batch[row]), np.asarray(pawn), rtol=1e-5, atol=1e-6
            )

    def test_jit_of_jacrev_compiles_and_the_derivative_is_zero(self, given_ishigami_xy):
        """T4: ``jit(jacrev(...))`` compiles, and the answer is a structural zero.

        A PAWN index reads the *ordering* of the outputs and the bin an input
        falls in, never the values themselves. Both are piecewise constant, so
        the derivative is exactly 0 almost everywhere. This test therefore
        checks two different things: that the core traces under reverse-mode
        differentiation at all, and that what comes back is the honest zero of
        a rank statistic rather than a NaN.
        """
        X, Y = given_ishigami_xy

        def total(scale):
            return indices(ishigami.PROBLEM, X, Y * scale, n_classes=8)[0].sum()

        jac = float(jax.jit(jax.jacrev(total))(1.0))

        assert np.isfinite(jac)
        assert jac == 0.0

    def test_an_all_empty_parameter_is_nan_without_a_warning(self, given_ishigami_xy, recwarn):
        """T4: the core drops the host sync that the empty-bin warning needs.

        ``analyze`` reads the emptiness back to the host and warns. The core
        cannot, because a warning needs a concrete value, so it returns NaN
        and says nothing.
        """
        X, Y = given_ishigami_xy
        # Far outside the declared bounds, so every sample of that column
        # takes the out-of-range sentinel and no bin is filled.
        X = X.at[:, 0].set(1e6)

        with pytest.warns(JaxgsaWarning, match="all bins empty"):
            result = analyze(ishigami.PROBLEM, X, Y, n_classes=8)
        assert np.isnan(np.asarray(result.pawn)[0])

        recwarn.clear()
        (pawn,) = indices(ishigami.PROBLEM, X, Y, n_classes=8)

        assert np.isnan(np.asarray(pawn)[0])
        assert [w for w in recwarn if issubclass(w.category, JaxgsaWarning)] == []

    # Each marginal family reaches ``cdf_to_unit_interval`` by a different
    # branch, and two of those branches used to break tracing in different
    # ways: a truncated Gaussian read ``X`` on the host through an external
    # CDF implementation, and *every* Gaussian, truncated or not, took
    # ``float()`` of a tracer while
    # standardising. They were separate defects, so they get separate cases.
    _MARGINALS: dict[str, InputSpecValue] = {
        "uniform": (0.0, 1.0),
        "gaussian": {"dist": "gaussian", "mean": 0.3, "variance": 2.0},
        "truncated": {
            "dist": "gaussian",
            "mean": 0.0,
            "variance": 1.0,
            "low": -1.5,
            "high": 2.0,
        },
        # Both bounds far out in the upper tail. The direct
        # ``(Phi(z) - Phi(a)) / (Phi(b) - Phi(a))`` form cancels to noise here,
        # so this case pins the survival-function branch of the transform.
        "upper_tail": {
            "dist": "gaussian",
            "mean": 0.0,
            "variance": 1.0,
            "low": 5.0,
            "high": 6.0,
        },
    }

    @pytest.mark.parametrize("marginal", sorted(_MARGINALS))
    def test_every_marginal_traces_and_matches_analyze(self, marginal):
        """T4: ``jit`` holds for every marginal family, not only uniform.

        A uniform-only contract test passes while the Gaussian branch of the
        unit-interval transform cannot be traced at all, which is exactly the
        state this package shipped in. The eager comparison against ``analyze``
        and the jitted comparison against the eager core are both needed: the
        first is the value contract, the second is the traceability one, and a
        host read inside the transform breaks only the second.
        """
        problem = Problem.from_dict({"a": self._MARGINALS[marginal], "b": (0.0, 1.0)})
        X = jnp.asarray(monte_carlo(problem, n_samples=1200, seed=17))
        Y = jnp.sin(X[:, 0]) + 0.5 * X[:, 1]

        result = analyze(problem, X, Y, n_classes=6)
        (pawn,) = indices(problem, X, Y, n_classes=6)
        np.testing.assert_array_equal(np.asarray(pawn), np.asarray(result.pawn))

        (pawn_jit,) = jax.jit(lambda outputs: indices(problem, X, outputs, n_classes=6))(Y)
        np.testing.assert_allclose(np.asarray(pawn_jit), np.asarray(pawn), rtol=1e-6)


class TestBinCountDiagnostic:
    """Tier T4 (internal consistency): the contributing-bin diagnostic."""

    def test_full_bins_report_n_classes_and_match_pawn_shape(self, given_ishigami_xy):
        X, Y = given_ishigami_xy
        result = analyze(ishigami.PROBLEM, X, Y, n_classes=10)
        n_valid = np.asarray(result.n_valid_classes)
        assert n_valid.shape == np.asarray(result.pawn).shape
        # 2048 samples over 10 equal-probability bins: every bin holds
        # about two hundred samples, so every bin contributes.
        np.testing.assert_array_equal(n_valid, np.full_like(n_valid, 10))

    def test_sparse_bins_warn_and_name_the_fix(self):
        """A parameter whose samples pile into few bins gets one warning."""
        problem = Problem(names=("narrow", "wide"), bounds=((0.0, 1.0), (0.0, 1.0)))
        rng = np.random.default_rng(0)
        X = np.column_stack(
            [
                # All mass in the first of 10 equal-width bins: 1/10 bins
                # contribute, which is below half.
                rng.uniform(0.0, 0.05, size=64),
                rng.uniform(0.0, 1.0, size=64),
            ]
        )
        Y = X[:, 0] + X[:, 1]
        with pytest.warns(JaxgsaWarning, match="fewer bins .* or more samples"):
            result = analyze(problem, jnp.asarray(X), jnp.asarray(Y), n_classes=10)
        n_valid = np.asarray(result.n_valid_classes)
        assert n_valid[0] == 1
        assert n_valid[1] > 5

    def test_all_empty_warning_is_not_doubled(self):
        """A fully out-of-range parameter keeps its own warning, once."""
        import warnings as _warnings

        problem = Problem(names=("out", "ok"), bounds=((0.0, 1.0), (0.0, 1.0)))
        X = np.column_stack(
            [
                np.full(32, 2.0),  # outside the declared bounds: every bin empty
                np.linspace(0.0, 1.0, 32),
            ]
        )
        Y = X[:, 1]
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            analyze(problem, jnp.asarray(X), jnp.asarray(Y), n_classes=4)
        empty = [w for w in caught if "all bins empty" in str(w.message)]
        sparse = [w for w in caught if "fewer bins" in str(w.message)]
        assert len(empty) == 1
        assert not sparse


def test_pawn_n_classes_and_n_valid_classes(given_ishigami_xy):
    X, Y = given_ishigami_xy
    result = analyze(ishigami.PROBLEM, X, Y, n_classes=5, verbose=False)
    assert result.n_valid_classes.shape == result.pawn.shape
    kwargs: dict[str, Any] = {"n_bins": 5, "verbose": False}
    with pytest.raises(TypeError):
        analyze(ishigami.PROBLEM, X, Y, **kwargs)


PROBLEM = Problem(names=("a", "b", "c"), bounds=((0.0, 1.0),) * 3)


def _data(n: int = 1000):
    X = np.random.default_rng(0).random((n, 3)).astype(np.float32)
    y = (X[:, 0] + 0.3 * X[:, 1]).astype(np.float32)
    return jnp.asarray(X), jnp.asarray(y)


def test_quantile_interval_is_centred_on_the_estimate() -> None:
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pawn.analyze(
            PROBLEM,
            X,
            y,
            n_bootstrap=100,
            key=jax.random.key(0),
            verbose=False,
            keep_replicates=True,
        )
    assert isinstance(r, pawn.PAWNResult)
    assert r.ci is not None and r.ci.replicates is not None
    draws = np.asarray(r.ci.replicates["pawn"])
    point = np.asarray(r.pawn)
    conf = np.asarray(r.pawn_conf)
    mid_raw = np.quantile(draws, [0.025, 0.975], axis=0).mean(axis=0)
    # The stored draws are raw (their mean is above the point for a null parameter).
    assert draws.mean(0)[2] > point[2]
    # The interval is shifted down by the mean excess.
    shift = draws.mean(0) - point
    np.testing.assert_allclose(
        conf.mean(axis=0) if conf.shape[0] != 2 else conf.mean(0),
        mid_raw - shift,
        rtol=1e-4,
        atol=1e-5,
    )


def test_constant_output_ks_is_exactly_zero() -> None:
    n = 1000
    X = jnp.asarray(np.random.default_rng(0).random((n, 3)).astype(np.float32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pawn.indices(PROBLEM, X, jnp.ones(n, jnp.float32))
    assert float(jnp.max(jnp.abs(r.pawn))) == 0.0


def test_ks_matches_scipy_to_one_ulp() -> None:
    rng = np.random.default_rng(3)
    n = 503
    y = np.sort(rng.normal(size=n)).astype(np.float32)
    bins = rng.integers(0, 4, size=(n, 1)).astype(np.int32)
    got = np.asarray(_ks_from_sorted(jnp.asarray(y), jnp.asarray(bins), 4))[0]
    for c in range(4):
        ref = stats.ks_2samp(y[bins[:, 0] == c], y).statistic
        assert abs(got[c] - ref) <= 6e-8


def test_count_cumsum_is_int32_and_exact() -> None:
    oh = jnp.asarray((np.random.default_rng(0).random((1000, 3)) > 0.5).astype(np.float32))
    out = _count_cumsum(oh)
    assert out.dtype == jnp.int32
    np.testing.assert_array_equal(
        np.asarray(out), np.cumsum(np.asarray(oh), axis=0).astype(np.int32)
    )


@pytest.mark.parametrize(("dtype", "statistic"), [("float64", "median"), ("float32", "max")])
def test_bootstrap_from_counts_equals_the_gathered_resample(dtype, statistic, monkeypatch):
    """Tied outputs, excluded rows, an empty bin and a bin with one row included."""
    from jaxgsa._core.bootstrap import chain_keys, draw_rows
    from jaxgsa.pawn import _analyze

    with jax.enable_x64(dtype == "float64"):
        rng = np.random.default_rng(0)
        n = 200
        X = rng.random((n, 3))
        Y = np.stack([X[:, 0] + X[:, 1] ** 2, np.round(3 * X[:, 0]), np.full(n, 2.0)], axis=1)
        bins = np.floor(5 * X).astype(np.int32)
        bins[:40, 1] = -1
        bins[bins[:, 2] == 3, 2] = 4
        bins[7, 2] = 3
        keys = chain_keys(jax.random.key(0), 12)
        got = _analyze._boot_columns(jnp.asarray(bins), jnp.asarray(Y, dtype), keys, 5, statistic)
        assert got.dtype == dtype
        for r, key in enumerate(keys):
            rows = np.asarray(draw_rows(key, n))
            ks = _analyze._ks_columns(jnp.asarray(bins[rows]), jnp.asarray(Y[rows], dtype), 5)
            want = _analyze._aggregate_ks(ks, statistic)
            np.testing.assert_allclose(got[r], want, atol=3e-7 if dtype == "float32" else 1e-14)
        if dtype == "float32":
            # The route for more rows than the uint32 counts allow.
            monkeypatch.setattr(_analyze, "_MAX_UINT32_N", 100)
            by_rank = _analyze._boot_columns(
                jnp.asarray(bins), jnp.asarray(Y, dtype), keys, 5, statistic
            )
            np.testing.assert_allclose(got, by_rank, atol=3e-7)
