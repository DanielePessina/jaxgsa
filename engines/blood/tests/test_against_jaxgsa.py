"""The Blood kernels against jaxgsa and the analytical indices. Run with jaxgsa's environment."""

import jax.numpy as jnp
import jaxgsa
import numpy as np
import pytest
from jaxgsa.benchmarks import ishigami, sobol_g
from jaxgsa.sobol._analyze import _separate_output_values
from jaxgsa.sobol._estimators import moment_form

import jaxgsa_blood

BENCH = {"ishigami": ishigami, "sobol_g": sobol_g}


def design(problem, n, second, model):
    """Return the jaxgsa design, the unique-row outputs and the expanded outputs."""
    s = jaxgsa.sobol.sample(problem, base_n=n, calc_second_order=second, seed=1, verbose=False)
    y = np.asarray(model(jnp.asarray(s.samples)))
    return s, y, y[np.asarray(s.expanded_to_unique)]


def wave(slices):
    """A Sobol-G model with ``slices`` outputs of different scale and offset."""

    def model(X):
        t = jnp.linspace(0.0, 10.0, slices)
        g = sobol_g.evaluate(X)[:, None]
        return 1e3 * t + g * jnp.exp(-t * X[:, 1, None]) + X[:, 2, None] * jnp.sin(t)

    return model


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("n", [2, 64, 4096])
@pytest.mark.parametrize("name", BENCH)
def test_single_output_matches_jaxgsa(name, n, second):
    s, y, Y = design(BENCH[name].PROBLEM, n, second, BENCH[name].evaluate)
    ref = jaxgsa.sobol.analyze(s, jnp.asarray(y), verbose=False)
    S1, ST, S2 = jaxgsa_blood.point(Y, len(s.problem.names), second=second)
    np.testing.assert_allclose(S1[:, 0], ref.S1, atol=1e-10)
    np.testing.assert_allclose(ST[:, 0], ref.ST, atol=1e-10)
    if second:
        np.testing.assert_allclose(S2[..., 0], ref.S2, atol=1e-10)


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("slices", [2, 3, 5, 300])
def test_many_outputs_match_jaxgsa(slices, second):
    s, y, Y = design(sobol_g.PROBLEM, 512, second, wave(slices))
    ref = jaxgsa.sobol.analyze(s, jnp.asarray(y), verbose=False)
    S1, ST, S2 = jaxgsa_blood.point(Y, 8, second=second)
    np.testing.assert_allclose(S1.T, ref.S1, atol=1e-8)
    np.testing.assert_allclose(ST.T, ref.ST, atol=1e-8)
    if second:
        np.testing.assert_allclose(np.moveaxis(S2, -1, 0), ref.S2, atol=1e-8)


@pytest.mark.parametrize("name", BENCH)
def test_analytical(name):
    bm = BENCH[name]
    s, _, Y = design(bm.PROBLEM, 16384, True, bm.evaluate)
    S1, ST, _ = jaxgsa_blood.point(Y, len(s.problem.names), second=True)
    exact = bm.analytical_indices()
    S1x, STx = (exact["S1"], exact["ST"]) if isinstance(exact, dict) else exact[:2]
    np.testing.assert_allclose(S1[:, 0], S1x, atol=0.01)
    np.testing.assert_allclose(ST[:, 0], STx, atol=0.01)


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("slices", [1, 5])
def test_draws_match_jaxgsa_for_the_same_resamples(slices, second):
    """Feed both libraries one set of counts, so the draws must agree one by one."""
    n, d = 128, 8
    _, _, Y = design(sobol_g.PROBLEM, n, second, wave(slices))
    counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=50).astype(float)
    got = jaxgsa_blood.draws(Y, d, counts, second=second)
    A, AB, BA, B = _separate_output_values(jnp.asarray(Y), d, second)
    feats, finalize = moment_form("saltelli-jansen", second, d)
    up = np.triu_indices(d, 1)
    for s in range(slices):
        ba = BA[..., s] if second else None
        F = feats(A[:, s], AB[..., s], B[:, s], ba)
        cross = jnp.einsum("rn,nj,nk->rjk", counts, ba, AB[..., s]) if second else None
        S1, ST, S2 = finalize(counts @ F, cross, n)
        want = [S1.T, ST.T]
        if second:
            want.append(np.asarray(0.5 * (S2 + S2.transpose(0, 2, 1)))[:, up[0], up[1]].T)
        np.testing.assert_allclose(got[:, s], np.concatenate(want), atol=1e-8)


def test_intervals_agree_statistically():
    """The random draws differ, so compare widths and centres over many outputs."""
    s, y, Y = design(sobol_g.PROBLEM, 512, True, wave(20))
    ref = jaxgsa.sobol.analyze(s, jnp.asarray(y), n_bootstrap=4000, key=0, verbose=False)
    got = jaxgsa_blood.bootstrap(Y, 8, second=True, n_bootstrap=4000)
    for part, conf in ((got[:8], ref.S1_conf), (got[8:16], ref.ST_conf)):
        want = np.moveaxis(np.asarray(conf), 0, -1).swapaxes(0, 1)
        width = want[..., 1] - want[..., 0]
        assert np.abs((part - want) / width[..., None]).max() < 0.12
    up = np.triu_indices(8, 1)
    want = np.asarray(ref.S2_conf)[:, :, up[0], up[1]].transpose(2, 1, 0)
    width = want[..., 1] - want[..., 0]
    assert np.abs((got[16:] - want) / width[..., None]).max() < 0.12


@pytest.mark.parametrize("value", [0.0, 0.1, -3e7])
@pytest.mark.parametrize("slices", [1, 6])
def test_constant_a_and_b_is_nan(slices, value):
    """Constant A and B rows make every index undefined, whatever the other rows hold."""
    n, d = 100, 3
    Y = np.full((n, d + 2, slices), value)
    assert all(np.isnan(x).all() for x in jaxgsa_blood.point(Y.reshape(-1, slices), d)[:2])
    Y[:, 1 : d + 1] += np.random.default_rng(0).normal(size=(n, d, slices))
    assert all(np.isnan(x).all() for x in jaxgsa_blood.point(Y.reshape(-1, slices), d)[:2])


def test_constant_resamples_are_nan_and_others_are_not():
    """A rare 0/1 output: a resample that misses every 1 has zero variance."""
    n, d = 32, 2
    Y = np.zeros((n, d + 2))
    Y[5] = 1.0
    counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=200).astype(float)
    got = jaxgsa_blood.draws(Y.reshape(-1, 1), d, counts)
    missed = counts[:, 5] == 0
    assert missed.any() and not missed.all()
    assert np.isnan(got[:, 0][:, missed]).all()
    # A resample made of row 5 alone would be constant too, but none is.
    assert np.isfinite(got[:, 0][:, ~missed]).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("slices", [1, 6])
def test_non_finite_output_makes_every_index_of_its_slice_nan(slices, second, bad, dtype):
    """As in jaxgsa, whichever row of the group (A, AB, BA or B) holds the bad value."""
    n, d = 64, 3
    step = 2 * d + 2 if second else d + 2
    clean = np.random.default_rng(0).normal(size=(n * step, slices)).astype(dtype)

    def fields(Y):
        point = [x for x in jaxgsa_blood.point(Y, d, second=second) if x is not None]
        return [*point, jaxgsa_blood.bootstrap(Y, d, second=second, n_bootstrap=20).swapaxes(1, 2)]

    want = fields(clean)
    for row in range(step):
        Y = clean.copy()
        Y[7 * step + row, 0] = bad
        for x, z in zip(fields(Y), want, strict=True):
            assert np.isnan(x[..., 0]).all(), row
            np.testing.assert_allclose(x[..., 1:], z[..., 1:], rtol=1e-4, atol=1e-5)


def test_large_offset_and_scale_do_not_move_the_indices():
    _, _, Y = design(sobol_g.PROBLEM, 1024, True, wave(3))
    a = jaxgsa_blood.point(Y, 8, second=True)
    b = jaxgsa_blood.point(1e-9 * Y + 1e-3, 8, second=True)
    for x, z in zip(a, b, strict=True):
        np.testing.assert_allclose(x, z, atol=1e-6)


def test_bad_row_count_is_refused():
    with pytest.raises(ValueError, match="Saltelli"):
        jaxgsa_blood.point(np.zeros((11, 1)), 3)
