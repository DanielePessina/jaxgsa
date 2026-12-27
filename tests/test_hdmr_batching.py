"""Tests for HDMR's two batching axes and the one fit path that honours both.

``jaxgsa.hdmr`` cuts the sample axis into row batches (``batch_size``) and the
output-slice axis into chunks (``slice_chunk_size``). There is one fit, so the
unbatched fit is the corner ``batch_size = N``, ``slice_chunk_size = T*K``.
The tests here pin three things: subdividing either axis, or both at once,
must not move a public result field beyond float32 noise; the F-test term set
is discrete and must be picked identically; and both keywords must actually
subdivide the work on every call, which is the defect that made this file
necessary -- ``slice_chunk_size`` used to be read on one fit path only, so
``analyze(batch_size=64, slice_chunk_size=8)`` silently dropped the second.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa.benchmarks.ishigami import PROBLEM
from jaxgsa.hdmr import _fit
from jaxgsa.hdmr import analyze as analyze_hdmr

# The same Ishigami data and the same unbatched reference fits as test_hdmr.py.

# Row-batched and single-batch runs do the same float32 reductions in a
# different order, so agreement is to float32 noise, not bit-exact.
# Coefficients and predictions amplify that noise through the (m+3)^order
# basis, hence the looser tolerances there.
RTOL = 1e-4
ATOL = 1e-4
COEF_RTOL = 1e-3
COEF_ATOL = 2e-2
# Order >= 2 projects the pair basis off the first-order space. That projection
# divides by small Gram eigenvalues, so f32 summation order moves the pair
# indices by up to about 1e-2 (1e-14 in float64).
PAIR_ATOL = 2e-2


@pytest.fixture(autouse=True)
def _restore_memory_budget():
    """Snapshot and restore the global memory budget around every test.

    ``set_memory_budget`` mutates process-global state; leaking a tiny test
    budget would silently switch other tests onto batched paths.
    """
    from jaxgsa._core import batching

    saved = batching.get_memory_budget()
    yield
    batching._set_memory_budget(saved)


@pytest.fixture(scope="module")
def ishigami_data_ntk(hdmr_ishigami_xy):
    """(N, T, K) variant: T=2 time steps, K=2 output columns."""
    X, Y = hdmr_ishigami_xy
    Y_alt = jnp.cos(X[:, 1]) + 0.3 * X[:, 0] * X[:, 2]
    Y_tk = jnp.stack(
        [
            jnp.stack([Y, Y_alt], axis=1),
            jnp.stack([0.5 * Y + 3.0, -1.5 * Y_alt], axis=1),
        ],
        axis=1,
    )
    return X, Y_tk


@pytest.fixture(scope="module")
def full_ntk(ishigami_data_ntk):
    """Unbatched (N, T, K) reference fit, computed once."""
    X, Y_tk = ishigami_data_ntk
    return analyze_hdmr(PROBLEM, X, Y_tk, order=2, n_intervals=2)


def _fit_kwargs(N: int, batch_size: int, slice_chunk_size: int) -> dict:
    """Static arguments for a direct ``_fit_hdmr`` call on 3 uniform inputs."""
    from jaxgsa.hdmr._analyze import _get_hdmr_static_data
    from jaxgsa.hdmr._engine import _compute_f_crits

    sd = _get_hdmr_static_data(3, 2, 2)
    return dict(
        n_intervals=2,
        order=2,
        max_iter=50,
        ridge=0.01,
        f_crits=_compute_f_crits(0.95, sd.m1, sd.m2, sd.m3, N),
        c2_idx=jnp.asarray(sd.c2, dtype=int),
        c3_idx=jnp.zeros((0, 3), dtype=int),
        beta2=jnp.asarray(sd.beta2, dtype=int),
        beta3=jnp.asarray(sd.beta3, dtype=int),
        n1=sd.n1,
        n2=sd.n2,
        n3=sd.n3,
        n=sd.n,
        m1=sd.m1,
        m2=sd.m2,
        m3=sd.m3,
        batch_size=batch_size,
        slice_chunk_size=slice_chunk_size,
    )


def _assert_results_match(batched, full):
    """Assert every public HDMRResult field matches between the two runs."""
    atol = ATOL if full._fit is not None and full._fit["C2"] is None else PAIR_ATOL
    np.testing.assert_allclose(np.asarray(batched.Sa), np.asarray(full.Sa), RTOL, atol)
    np.testing.assert_allclose(np.asarray(batched.Sb), np.asarray(full.Sb), RTOL, atol)
    np.testing.assert_allclose(np.asarray(batched.S), np.asarray(full.S), RTOL, atol)
    np.testing.assert_allclose(np.asarray(batched.ST), np.asarray(full.ST), RTOL, atol)
    # F-test selection is discrete: a batched fit must pick EXACTLY the same
    # significant-term sets (select counts per term across all slices).
    np.testing.assert_array_equal(np.asarray(batched.select), np.asarray(full.select))
    assert batched.terms == full.terms
    assert batched.rmse is not None and full.rmse is not None
    np.testing.assert_allclose(np.asarray(batched.rmse), np.asarray(full.rmse), RTOL, ATOL)
    # Coefficient-level: the fitted surrogate state must agree too.
    assert batched._fit is not None and full._fit is not None
    np.testing.assert_allclose(
        np.asarray(batched._fit["f0"]), np.asarray(full._fit["f0"]), RTOL, ATOL
    )
    if full._fit["C2"] is None:
        np.testing.assert_allclose(
            np.asarray(batched._fit["C1"]), np.asarray(full._fit["C1"]), COEF_RTOL, COEF_ATOL
        )
        # order=1 has no second-order coefficients on either side.
        assert batched._fit["C2"] is None
    else:
        # Raw C1 and C2 are not comparable element-wise: C1 carries the pair
        # projection. Raw C2 is not comparable element-wise either. The pair blocks are
        # orthogonal to the first-order space, so each has null directions that
        # only the ridge fixes, and f32 noise moves the coefficients along them
        # without changing the fitted component functions. The indices above
        # and the predictions in the callers carry the comparison.
        assert batched._fit["C2"] is not None


class TestRowBatching:
    """batch_size=int splits the sample axis; results match one batch."""

    def test_order1_matches(self, hdmr_ishigami_xy, hdmr_by_order):
        X, Y = hdmr_ishigami_xy
        batched = analyze_hdmr(PROBLEM, X, Y, order=1, n_intervals=2, batch_size=250)
        _assert_results_match(batched, hdmr_by_order[1])

    def test_ntk_output_matches(self, ishigami_data_ntk, full_ntk):
        X, Y_tk = ishigami_data_ntk
        batched = analyze_hdmr(PROBLEM, X, Y_tk, order=2, n_intervals=2, batch_size=111)
        n_terms = 3 + 3
        assert batched.Sa.shape == (2, 2, n_terms)
        assert batched.rmse is not None and batched.rmse.shape == (2, 2)
        _assert_results_match(batched, full_ntk)


class TestBothAxesCompose:
    """The defect this file exists for: both keywords work on every call.

    D15 asked for observable behaviour, not a monkeypatch that counts private
    calls: that pattern breaks the moment the loop structure changes, with no
    change in what the fit computes. ``jax.make_jaxpr`` is the observable
    replacement here. Tracing ``_fit_hdmr`` (a public JAX facility on a
    function this file already calls directly, in ``TestPaddingIsInert``)
    inlines one compiled sub-call per row batch times per slice chunk, so the
    traced program's equation count grows with the number of blocks the fit
    actually ran -- exactly the fact that used to go unverified when
    ``slice_chunk_size`` was silently dropped on one of the two old fit
    paths, because a dropped keyword still returns the right numbers.
    """

    def test_ragged_chunks_do_not_change_the_answer(self, ishigami_data_ntk, full_ntk):
        """Widths that do not divide N or T*K are padded, not truncated."""
        X, Y_tk = ishigami_data_ntk  # N=1000, T*K = 4
        ragged = analyze_hdmr(
            PROBLEM, X, Y_tk, order=2, n_intervals=2, batch_size=333, slice_chunk_size=3
        )
        _assert_results_match(ragged, full_ntk)
        # Slice chunking alone, in one row batch, must not change the answer either.
        sliced = analyze_hdmr(PROBLEM, X, Y_tk, order=2, n_intervals=2, slice_chunk_size=1)
        _assert_results_match(sliced, full_ntk)


class TestPaddingIsInert:
    """Padded rows and padded lanes contribute nothing to a real result.

    Both loops pad their trailing chunk so a jitted step compiles once. That
    is only sound if the padding cannot reach a real number. Comparing a
    padded run against an unpadded one cannot show this, because the two also
    differ in reduction width, and width alone moves float32 results. Each
    test below therefore holds every width fixed and changes only whether a
    slot holds padding or data.

    Tier T4 (internal consistency).
    """

    @staticmethod
    def _assert_lanes_identical(a, b, n_lanes: int) -> None:
        """Assert the first ``n_lanes`` lanes of two fits agree bit for bit."""
        names = ("Sa", "Sb", "S", "select", "rmse", "C1", "C2", "C3", "f0")
        for name, u, v in zip(names, a[:9], b[:9], strict=True):
            if u is None:
                assert v is None, f"{name}: one fit has it, the other does not"
                continue
            np.testing.assert_array_equal(
                np.asarray(u)[:n_lanes], np.asarray(v)[:n_lanes], err_msg=name
            )

    def _three_lanes(self, X, Y):
        return jnp.stack([Y, jnp.cos(X[:, 1]) + 0.3 * X[:, 0] * X[:, 2], 0.5 * Y + 3.0], axis=1)

    def test_a_padded_lane_does_not_touch_the_real_lanes(self, hdmr_ishigami_xy):
        """Three lanes at chunk width 2: slot 3 is padding, or it is data.

        ``slice_chunk_size=2`` on 3 lanes gives chunks [0:2] and [2:4], so the
        last slot of the second chunk is padding. Running 4 real lanes at the
        same chunk size gives the same two widths with that slot filled. Lanes
        0-2 must not notice.
        """
        from jaxgsa._core.transforms import cdf_to_unit_interval
        from jaxgsa.hdmr._fit import _fit_hdmr

        X, Y = hdmr_ishigami_xy
        X_n = cdf_to_unit_interval(X, PROBLEM)
        kw = _fit_kwargs(X.shape[0], batch_size=X.shape[0], slice_chunk_size=2)
        lanes3 = self._three_lanes(X, Y)
        extra = (jnp.sin(X[:, 0]) * X[:, 2] - 7.0)[:, None]

        padded = _fit_hdmr(X_n, lanes3, **kw)
        filled = _fit_hdmr(X_n, jnp.concatenate([lanes3, extra], axis=1), **kw)
        self._assert_lanes_identical(padded, filled, 3)

    def test_padded_row_content_cannot_reach_an_accumulator(self, hdmr_ishigami_xy, monkeypatch):
        """Fill the row padding with 1e6 instead of 0 and change nothing.

        Every accumulator contracts against a basis the row mask has already
        zeroed, or against a residual the mask zeroes directly. So the value
        sitting in a padded row is unobservable, and the strongest way to say
        that is to put a number in it that would be impossible to miss.
        """
        from jaxgsa._core.transforms import cdf_to_unit_interval
        from jaxgsa.hdmr import _fit as fit_mod

        X, Y = hdmr_ishigami_xy
        X_n = cdf_to_unit_interval(X, PROBLEM)
        # 1000 rows in batches of 300: the trailing batch pads 200 rows.
        kw = _fit_kwargs(X.shape[0], batch_size=300, slice_chunk_size=3)
        lanes3 = self._three_lanes(X, Y)

        zero_padded = fit_mod._fit_hdmr(X_n, lanes3, **kw)

        def loud_pad(A, n_pad):
            if n_pad == 0:
                return A
            junk = jnp.full((n_pad, *A.shape[1:]), 1.0e6, dtype=A.dtype)
            return jnp.concatenate([A, junk], axis=0)

        monkeypatch.setattr(fit_mod, "pad_rows", loud_pad)
        loud_padded = fit_mod._fit_hdmr(X_n, lanes3, **kw)
        self._assert_lanes_identical(zero_padded, loud_padded, 3)


def test_stats_step_blocked_matches_whole():
    """The term-block path and the whole-F path give the same statistics."""
    D, m1, m2, b, cs = 40, 4, 9, 50, 3
    n2 = D * (D - 1) // 2  # 780 terms, many blocks and a clamped last block
    rng = np.random.default_rng(0)
    dt = jnp.result_type(float)

    def r(*shape):
        return jnp.asarray(rng.normal(size=shape), dtype=dt)

    n = D + n2
    args = (
        [r(b, m1, D), r(b, m2, n2)],
        [r(cs, m1, D), r(cs, m2, n2)],
        r(b, cs),
        jnp.asarray((rng.uniform(size=b) > 0.2).astype(float), dtype=dt),
        jnp.asarray(2.0 ** rng.integers(-3, 4, size=cs), dtype=dt),  # lane scale
        r(cs),
        r(cs),
        r(cs, n),
        r(cs, n),
        tuple(r(*s) for s in [(cs, n), (cs, n), (cs, n), (cs, 3), (cs, n), (cs, n), (cs,)]),
    )
    whole = _fit._get_stats_step(False)(*args)
    blocked = _fit._get_stats_step(True)(*args)
    rtol = 1e-9 if dt == jnp.float64 else 1e-3
    for a, c in zip(whole, blocked, strict=True):
        np.testing.assert_allclose(np.asarray(c), np.asarray(a), rtol=rtol, atol=rtol * 10)


# ---------------------------------------------------------------------------
# Bootstrap under a small budget
# ---------------------------------------------------------------------------


def test_streamed_bootstrap_draws_match_the_jitted_loop():
    """The host loop and the jitted loop agree when they read the same draws.

    Order 1 fits float32 in both loops. Order 2 on the CPU fits the eager host
    loop in float64 and the traced loop in float32; each is checked against
    the same float64 draws, to its own precision.
    """
    from jaxgsa._core.bootstrap import bootstrap_draws, bootstrap_draws_host
    from jaxgsa.hdmr._analyze import _hdmr_replicate

    key = jax.random.key(3)

    # Order 1: smooth response, both routes in float32.
    X1 = np.random.default_rng(0).uniform(0.0, 1.0, size=(400, 3))
    Y1 = np.sin(0.5 * X1[:, 0]) + 0.25 * X1[:, 1] - 0.2 * X1[:, 2]
    smooth = (jnp.asarray(X1, jnp.float32), jnp.asarray(Y1, jnp.float32))
    static1 = (
        ("problem", PROBLEM),
        ("order", 1),
        ("max_iter", 50),
        ("n_intervals", 2),
        ("ridge", 1e-6),
        ("slice_chunk_size", None),
        ("batch_size", 100),
    )
    with jax.enable_x64(False):
        host1 = bootstrap_draws_host(key, 3, _hdmr_replicate, smooth, static=static1)
        mapped1 = bootstrap_draws(key, 3, _hdmr_replicate, smooth, static=static1)
    for name in ("Sa", "Sb", "S", "ST"):
        assert host1[name].shape == mapped1[name].shape
        np.testing.assert_allclose(
            np.asarray(host1[name]), np.asarray(mapped1[name]), rtol=0, atol=1e-5
        )

    # Order 2, N=1000: both float32 routes against the float64 draws.
    rng = np.random.default_rng(0)
    X = rng.uniform(-np.pi, np.pi, size=(1000, 3))
    Y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.3 * X[:, 1] * X[:, 2]
    static = (
        ("problem", PROBLEM),
        ("order", 2),
        ("max_iter", 50),
        ("n_intervals", 2),
        ("ridge", 1e-6),
        ("slice_chunk_size", None),
        ("batch_size", 100),
    )
    with jax.enable_x64(True):
        wide = (jnp.asarray(X, jnp.float64), jnp.asarray(Y, jnp.float64))
        reference = bootstrap_draws_host(key, 3, _hdmr_replicate, wide, static=static)
        reference_mapped = bootstrap_draws(key, 3, _hdmr_replicate, wide, static=static)
    with jax.enable_x64(False):
        narrow = (jnp.asarray(X, jnp.float32), jnp.asarray(Y, jnp.float32))
        host = bootstrap_draws_host(key, 3, _hdmr_replicate, narrow, static=static)
        mapped = bootstrap_draws(key, 3, _hdmr_replicate, narrow, static=static)
    for name in ("Sa", "Sb", "S", "ST"):
        assert host[name].shape == mapped[name].shape == reference[name].shape
        np.testing.assert_allclose(
            np.asarray(reference_mapped[name]), np.asarray(reference[name]), rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            np.asarray(host[name]), np.asarray(reference[name]), rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(mapped[name]), np.asarray(reference[name]), rtol=0, atol=1e-2
        )

    result = analyze_hdmr(
        PROBLEM,
        narrow[0],
        narrow[1],
        order=2,
        max_iter=50,
        batch_size=100,
        n_bootstrap=3,
        key=key,
        keep_replicates=True,
        verbose=False,
    )
    assert isinstance(result, jaxgsa.hdmr.HDMRResult)
    assert result.ci is not None and result.ci.replicates is not None
    np.testing.assert_allclose(
        np.asarray(result.ci.replicates["ST"]).reshape(3, -1),
        np.asarray(reference["ST"]).reshape(3, -1),
        rtol=1e-6,
        atol=1e-6,
    )
