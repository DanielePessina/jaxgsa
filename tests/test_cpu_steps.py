"""The NumPy steps of ``jaxgsa._core.cpu`` give the values of their JAX versions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa._core import bootstrap, cpu
from jaxgsa._core.fit_quality import all_finite

BOTH = pytest.mark.parametrize("x64", [False, True])
KEYS = [0, 7, 2**31 - 1]


def _data(key):
    return np.asarray(jax.random.key_data(key))


@pytest.mark.parametrize("seed", [*KEYS, 2**40, -3])
@BOTH
def test_the_key_of_a_seed(seed, x64):
    with jax.enable_x64(x64):
        if not x64 and seed == 2**40:
            pytest.skip("JAX itself refuses or wraps this seed without x64")
        got, want = cpu.seed_key(seed), jax.random.key(seed)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(_data(got), _data(want))


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("seed", KEYS)
def test_the_split_of_a_key(seed, raw):
    key = jax.random.PRNGKey(seed) if raw else jax.random.key(seed)
    want = jax.random.split(key, 5)
    for got, one in zip(bootstrap.split_key(key, 5), want, strict=True):
        np.testing.assert_array_equal(_data(got), _data(one))
    words = cpu.threefry_data(key)
    pairs = jax.vmap(lambda k: jax.random.key_data(jax.random.split(k)))(jax.random.split(key, 6))
    np.testing.assert_array_equal(cpu.split_keys(words, 6), pairs)
    chain, k = [], key
    for _ in range(6):
        k, sub = jax.random.split(k)
        chain.append(_data(jax.random.split(sub)))
    np.testing.assert_array_equal(cpu.chain_keys(words, 6), np.stack(chain))


@pytest.mark.parametrize("n", [1, 2, 10, 4096, 65_536, 70_000, 3_000_000])
@BOTH
def test_the_rows_are_those_of_randint(n, x64):
    """``2**32 mod n`` has a formula of its own above 65,536 rows."""
    with jax.enable_x64(x64):
        key = jax.random.key(3)
        got = bootstrap.draw_rows(bootstrap.resample_keys(key, 3)[2], n)
        want = jax.random.randint(jax.random.split(key, 3)[2], (n,), 0, n, dtype=jnp.int32)
        assert got.dtype == jnp.int32
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("n", [1, 2, 10, 1625, 1626, 70_000])
@BOTH
def test_the_order_is_that_of_permutation(n, x64):
    """1,626 items are the first number that takes two sorts by random bits."""
    with jax.enable_x64(x64):
        key = jax.random.key(3)
        got = bootstrap.draw_order(bootstrap.shuffle_keys(key, 3, n)[2], n)
        want = jax.random.permutation(jax.random.split(key, 3)[2], n)
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("impl", ["rbg", "unsafe_rbg"])
def test_another_generator_is_split_by_jax(impl):
    key = jax.random.key(3, impl=impl)
    assert cpu.threefry_data(key) is None
    rows = bootstrap.draw_rows(bootstrap.resample_keys(key, 3)[1], 50)
    want = jax.random.randint(jax.random.split(key, 3)[1], (50,), 0, 50, dtype=jnp.int32)
    np.testing.assert_array_equal(rows, want)
    order = bootstrap.draw_order(bootstrap.shuffle_keys(key, 3, 50)[1], 50)
    np.testing.assert_array_equal(order, jax.random.permutation(jax.random.split(key, 3)[1], 50))
    assert bootstrap.chain_keys(key, 4).shape == (4,)


def test_the_steps_leave_a_traced_key_to_jax():
    def rows(key):
        return bootstrap.draw_rows(bootstrap.resample_keys(key, 3)[1], 50)

    key = jax.random.key(3)
    np.testing.assert_array_equal(jax.jit(rows)(key), rows(key))


def _draws(kind):
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(60, 7, 4))
    draws[:, 1] *= 1e6
    if kind == "nan":
        draws[rng.random(draws.shape) < 0.1] = np.nan
        draws[:, 0, 0] = np.nan
        draws[1:, 0, 1] = np.nan
    if kind == "inf":
        draws[3, 2], draws[4, 2, 1], draws[:, 3, 3] = np.inf, -np.inf, np.inf
    return draws


@pytest.mark.parametrize("ci_method", ["quantile", "gaussian"])
@pytest.mark.parametrize("kind", ["plain", "nan", "inf"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_interval_and_the_mean(kind, ci_method, dtype, monkeypatch):
    with jax.enable_x64(dtype == "float64"):
        draws = jnp.asarray(_draws(kind), dtype)
        estimate = draws[0]

        def both():
            ends = bootstrap.ci_array(estimate, draws, conf_level=0.9, ci_method=ci_method)
            return ends, bootstrap.mean_of_draws(draws), bootstrap.count_dropped_draws(draws)

        ends, mean, (count, hit) = both()
        monkeypatch.setattr(cpu, "view", lambda a: None)
        want_ends, want_mean, (want_count, want_hit) = both()
        assert ends.dtype == mean.dtype == dtype
        rtol = 2e-6 if dtype == "float32" else 1e-12
        np.testing.assert_allclose(ends, want_ends, rtol=rtol, atol=rtol)
        np.testing.assert_allclose(mean, want_mean, rtol=rtol, atol=rtol * 1e6)
        assert count == want_count
        np.testing.assert_array_equal(hit, want_hit)


@pytest.mark.parametrize(
    "draws, want",
    [
        ([1, 2, 3, np.inf], [1.075, np.inf]),
        ([1, np.nan, 3, 5], [1.1, 4.9]),
        ([-np.inf, 2, 3, 4], [-np.inf, 3.925]),
        ([np.inf] * 4, [np.inf, np.inf]),
        ([np.nan] * 4, [np.nan, np.nan]),
        ([np.nan, 2, np.nan, np.nan], [2, 2]),
    ],
)
def test_the_percentiles_by_hand(draws, want):
    draws = np.array(draws, dtype=float)[:, None]
    got = cpu.interval_ends(draws[0], draws, conf_level=0.95, ci_method="quantile")
    np.testing.assert_allclose(got[:, 0], want, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(50, 7), (50, 2, 3, 4), (50,)])
def test_the_percentiles_of_many_columns(shape, dtype, monkeypatch):
    """Several threads order the columns in blocks. Only one block holds NaN values."""
    monkeypatch.setattr(cpu, "_QUANTILE_COLUMNS", 3)
    draws = np.random.default_rng(0).normal(size=shape).astype(dtype)
    if len(shape) > 1:
        draws[::4, ..., 1] = np.nan
        draws[0, ..., 2] = np.inf
    got = cpu.interval_ends(draws[0], draws, conf_level=0.9, ci_method="quantile")
    assert got.dtype == dtype and got.shape == (2, *shape[1:])
    want = np.nanquantile(draws.astype(float), [0.05, 0.95], axis=0)
    np.testing.assert_allclose(got, want, rtol=1e-6 if dtype == "float32" else 1e-13)


def test_the_dropped_draws_of_pairs():
    draws = np.zeros((5, 2, 3, 3))
    draws[1, 0, 0, 1] = draws[1, 0, 1, 0] = np.nan  # one pair, once
    draws[:, 1, 0, 2] = draws[:, 1, 2, 0] = np.nan  # NaN in every draw: not dropped
    draws[2, 0, 1, 1] = np.nan  # the diagonal is no pair
    for values in (draws, jnp.asarray(draws)):
        count, hit = bootstrap.count_dropped_draws(values, pairs=True)
        assert count == 1
        np.testing.assert_array_equal(hit, [False, True, False, False, False])


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "bool"])
def test_which_columns_are_constant(dtype):
    with jax.enable_x64(True):
        a = np.array([[1, 0], [1, 1], [1, 0]]).astype(dtype)
        found = cpu.column_range(jnp.asarray(a))
        assert found.finite
        np.testing.assert_array_equal(found.zero_variance(), [True, False])


def test_the_range_gives_no_verdict_where_the_variance_can_vanish():
    tiny = np.array([[0.0, 1.0], [1e-22, 1.0]], np.float32)
    assert cpu.column_range(tiny).zero_variance() is None
    assert cpu.column_range(np.array([[2**24], [2**24 + 1]])).zero_variance() is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_the_range_sees_a_value_that_is_not_finite(bad):
    a = np.ones((4, 20))
    assert cpu.column_range(a).finite and all_finite(a)
    a[2, 5] = bad
    assert not cpu.column_range(a).finite and not all_finite(a)
    assert not cpu.column_range(a).zero_variance()[5]


def test_the_range_leaves_a_traced_array_to_jax():
    seen = []
    jax.jit(lambda a: seen.append(cpu.column_range(a)) or a)(jnp.ones((3, 2)))
    assert seen == [None]
    assert cpu.column_range(np.empty((0, 2))) is None
