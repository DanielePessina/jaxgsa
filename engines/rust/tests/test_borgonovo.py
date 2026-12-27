"""Compare the compiled Borgonovo kernels with jaxgsa's, draw by draw, on the same class layout."""

import jax.numpy as jnp
import numpy as np
import pytest
from jaxgsa._core.partition import _build_class_indices, _categorical_class_layout, _class_layout
from jaxgsa.borgonovo._analyze import _run_delta_kernel

TOL = {np.float32: 1e-4, np.float64: 1e-10}
SETTINGS = {"grid_size": 100, "bw_factor": None, "degenerate_tol": 0.01, "degenerate_bw": None}


def _layout(n, r, *, levels=(), m=8, seed=0):
    """Return inputs, replicate rows and class groups: 3 continuous inputs, then categorical ones."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3))
    rows = np.vstack([np.arange(n), rng.integers(0, n, (r, n))]).astype(np.int32)
    take, sizes = _class_layout(n, m)
    members = _build_class_indices(jnp.asarray(x), jnp.asarray(rows), jnp.asarray(take))
    groups = [(np.asarray(members), np.broadcast_to(sizes, (r + 1, 3, m)))]
    if levels:
        codes = np.stack([rng.integers(0, k, n) for k in levels], axis=1)
        groups.append(_categorical_class_layout(codes, rows, list(levels)))
        x = np.hstack([x, codes])
    return x, rows, groups


def _outputs(x, seed=1):
    """Return columns of different shapes: smooth, skewed, bimodal, nearly exact, offset and scaled."""
    noise = np.random.default_rng(seed).normal(size=(x.shape[0], 3))
    smooth = x[:, 0] + 0.5 * x[:, 1] ** 2 + 0.1 * x[:, -1]
    return np.stack(
        [
            smooth + 0.1 * noise[:, 0],
            np.exp(3 * smooth),
            np.sign(noise[:, 1]) * 5 + x[:, 1],
            x[:, 0],
            np.floor(4 * x[:, 0]) + 1e-5 * noise[:, 2],
            1e3 + smooth,
            1e-9 * smooth,
        ],
        axis=1,
    )


def _compare(rust, y, rows, groups, dtype, tol=None, rtol=0, **changes):
    settings = {**SETTINGS, **changes}
    y = y.astype(dtype)
    pairs = [(jnp.asarray(c), jnp.asarray(n)) for c, n in groups]
    want = _run_delta_kernel(jnp.asarray(y), jnp.asarray(rows), pairs, None, slice_chunk_size=None, **settings)
    got = rust.borgonovo(y, rows, groups, **settings)
    for g, w in zip(got, want):
        assert g.shape == w.shape
    assert got[0].dtype == dtype
    np.testing.assert_allclose(got[0], want[0], rtol=rtol, atol=tol or TOL[dtype])
    np.testing.assert_allclose(got[1], want[1], rtol=rtol, atol=tol or TOL[dtype])
    np.testing.assert_array_equal(got[2], want[2])
    np.testing.assert_array_equal(got[3], want[3])
    return got


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [100, 1000])
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"grid_size": 2},
        {"grid_size": 7},
        {"grid_size": 401},
        {"bw_factor": 0.3},
        {"bw_factor": 0.02},
        {"bw_factor": 5.0},
        {"degenerate_bw": 0.2},
        {"degenerate_tol": 0.3},
    ],
    ids=str,
)
def test_every_draw_matches_jaxgsa(rust, dtype, n, changes):
    x, rows, groups = _layout(n, 6)
    _compare(rust, _outputs(x), rows, groups, dtype, **changes)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extreme_outputs_and_repeated_rows_match_jaxgsa(rust, dtype):
    """Some resamples miss the extreme value, and their moments must keep their digits."""
    x, rows, groups = _layout(400, 60)
    y = _outputs(x)
    y[[7, 8, 9], 0] = 1e2, -1e3, 1e4
    y[7, 1] = 1e4
    y[:, 2] = np.repeat(y[:100, 2], 4)
    # The grid is too coarse for the extreme column, so delta is up to 20 there.
    _compare(rust, y, rows, groups, dtype, rtol=5e-4 if dtype == np.float32 else 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_draw_does_not_depend_on_the_others(rust, dtype):
    """Few and many draws and columns take other paths through the kernel."""
    x, rows, groups = _layout(1000, 130)
    y = np.tile(_outputs(x), (1, 3)).astype(dtype)
    members, sizes = groups[0]
    whole = rust.borgonovo(y, rows, groups, **SETTINGS)
    tol = 2e-6 if dtype == np.float32 else 1e-12
    for draws, columns in ((slice(0, 1), slice(0, 1)), (slice(5, 7), slice(0, 7)), (slice(9, 60), slice(3, 4))):
        some = rust.borgonovo(y[:, columns], rows[draws], [(members[draws], sizes[draws])], **SETTINGS)
        for got, want in zip(some[:3], whole):
            np.testing.assert_allclose(got, want[draws][:, columns], rtol=0, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [100, 1000])
def test_kernels_narrower_than_the_grid_step_match_jaxgsa(rust, dtype, n):
    """Without the nearly atomic column: rounding of its grid decides the answer in both kernels."""
    x, rows, groups = _layout(n, 6)
    y = np.delete(_outputs(x), 4, axis=1)
    _compare(
        rust,
        y,
        rows,
        groups,
        dtype,
        tol=1e-3 if dtype == np.float32 else None,
        degenerate_tol=0.0,
        bw_factor=0.001,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_categorical_groups_match_jaxgsa(rust, dtype):
    """Uneven classes, an empty level slot and a second group."""
    x, rows, groups = _layout(300, 5, levels=(2, 5))
    assert (groups[1][1] == 0).any()
    _compare(rust, _outputs(x), rows, groups, dtype)
    _compare(rust, _outputs(x), rows, groups[1:], dtype)


def test_one_count_row_serves_every_input(rust):
    x, rows, groups = _layout(200, 3)
    y = _outputs(x)
    full = rust.borgonovo(y, rows, groups)
    shared = rust.borgonovo(y, rows, [(groups[0][0], groups[0][1][:, :1])])
    np.testing.assert_allclose(shared[0], full[0], rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_column_and_constant_resample_are_zero(rust, dtype):
    _, rows, groups = _layout(64, 3, m=4)
    y = np.stack([np.full(64, 0.0539), np.where(np.arange(64) == 5, 1.0, 0.0)], axis=1)
    rows[1] = 7
    members = np.array(groups[0][0])
    members[1] = 7
    got = _compare(rust, y, rows, [(members, groups[0][1])], dtype)
    assert (got[0][:, 0] == 0).all() and (got[1][:, 0] == 0).all()
    assert got[2][:, 0].all() and got[2][1, 1] and not got[2][0, 1]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_column_is_nan_and_leaves_the_others_alone(rust, bad):
    """JAX gives S1 = 0 here, so this checks the rule of the kernel by itself."""
    x, rows, groups = _layout(200, 3)
    y = _outputs(x)
    clean = rust.borgonovo(y, rows, groups)
    for row in (0, 77, 199):
        dirty = y.copy()
        dirty[row, 1] = bad
        got = rust.borgonovo(dirty, rows, groups)
        assert np.isnan(got[0][:, 1]).all() and np.isnan(got[1][:, 1]).all()
        np.testing.assert_allclose(np.delete(got[0], 1, axis=1), np.delete(clean[0], 1, axis=1), rtol=1e-12)


def test_bad_layouts_are_refused(rust):
    x, rows, groups = _layout(100, 2)
    y = _outputs(x)
    members, counts = groups[0]
    with pytest.raises(RuntimeError):
        rust.borgonovo(y[:-1], rows, groups)
    with pytest.raises(RuntimeError):
        rust.borgonovo(y, rows, [(members, counts + 1000)])
    outside = np.array(members)
    outside[1, 2, 3, 0] = 100
    with pytest.raises(RuntimeError):
        rust.borgonovo(y, rows, [(outside, counts)])
    assert np.isfinite(rust.borgonovo(y, rows, groups)[0]).all()
