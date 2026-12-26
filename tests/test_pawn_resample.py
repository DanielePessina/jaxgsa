"""The PAWN bootstrap of several outputs, against the kernels for one output."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa.pawn import _analyze, _resample

STATISTICS = ("median", "max", "mean")


def _sample(kind: str, N: int, D: int, M: int, n_classes: int, dtype: str):
    rng = np.random.default_rng(0)
    bins = rng.integers(0, n_classes, (N, D))
    Y = rng.normal(size=(N, M)).astype(dtype)
    if kind == "ties":
        Y = np.round(Y, 1)
    if kind == "excluded rows":
        bins[rng.random((N, D)) < 0.2] = -1
        bins[:, 0] = np.where(bins[:, 0] == 3, 2, bins[:, 0])  # an empty class
    if kind == "uneven classes":
        bins = np.minimum(rng.geometric(0.1, (N, D)) - 1, n_classes - 1)
    if kind == "constant output":
        Y[:, 1] = 1.0
    if kind == "non-finite output":
        Y[3, 0], Y[5, 1] = np.nan, np.inf
    return bins, Y


def _bootstrap(bins, Y, statistic, monkeypatch, *, host: bool, key=None, R=40, chunk=None):
    """Return the indices of the sample and of the resamples, shape ``(R + 1, M, D)``."""
    key = jax.random.key(3) if key is None else key
    with monkeypatch.context() as patch:
        patch.setattr(_analyze, "_MIN_HOST_OUTPUTS", 1 if host else 10**9)
        point, draws = _analyze._pawn_bootstrap(
            jnp.asarray(bins),
            jnp.asarray(Y)[:, None],
            int(bins.max()) + 1,
            statistic,
            chunk,
            key,
            R,
        )
    return np.concatenate([np.asarray(point)[None], np.asarray(draws)])[:, 0]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "kind, shape",
    [
        ("continuous", (257, 2, 3, 4)),
        ("ties", (500, 3, 4, 7)),
        ("excluded rows", (300, 3, 2, 10)),
        ("uneven classes", (400, 2, 3, 60)),
        ("constant output", (64, 1, 3, 3)),
        ("few rows", (16, 2, 2, 5)),
    ],
)
def test_the_two_routes_agree(kind, shape, dtype, monkeypatch):
    bins, Y = _sample(kind, *shape, dtype)
    with jax.enable_x64(dtype == "float64"):
        for statistic in STATISTICS:
            got = _bootstrap(bins, Y, statistic, monkeypatch, host=True)
            want = _bootstrap(bins, Y, statistic, monkeypatch, host=False)
            assert got.dtype == want.dtype == dtype
            np.testing.assert_allclose(got, want, atol=1e-6 if dtype == "float32" else 1e-14)


@pytest.mark.parametrize("change", ["int64", "chunk", "budget", "small tables", "rbg key"])
def test_the_settings_do_not_change_the_values(change, monkeypatch):
    bins, Y = _sample("ties", 300, 3, 5, 6, "float64")
    key = jax.random.key(3, impl="rbg") if change == "rbg key" else None
    chunk = 2 if change == "chunk" else None
    with jax.enable_x64(True):
        want = _bootstrap(bins, Y, "median", monkeypatch, host=False, key=key)
        if change == "int64":
            monkeypatch.setattr(_resample, "_MAX_INT32_N", 100)
        if change == "small tables":
            monkeypatch.setattr(_resample, "_MAX_TABLE_BYTES", 300 * 4 * 7)
        previous = jaxgsa.config.get_memory_budget()
        try:
            if change == "budget":
                jaxgsa.config.set_memory_budget(50_000)
            got = _bootstrap(bins, Y, "median", monkeypatch, host=True, key=key, chunk=chunk)
        finally:
            jaxgsa.config.set_memory_budget(previous)
    np.testing.assert_allclose(got, want, atol=1e-14)


def test_analyze_uses_the_route_for_several_outputs(monkeypatch):
    """Only the outputs that hold a NaN or an infinity get NaN indices."""
    problem = jaxgsa.Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0)})
    rng = np.random.default_rng(0)
    X = rng.random((400, 2))
    Y = np.sin(6 * X[:, :1]) * np.arange(1, 5) + X[:, 1:] + 0.1 * rng.normal(size=(400, 4))
    Y[3, 0], Y[5, 1] = np.nan, np.inf
    calls, run = [], _resample.run
    monkeypatch.setattr(_resample, "run", lambda *a, **k: calls.append(1) or run(*a, **k))

    def analyze():
        with pytest.warns(jaxgsa.JaxgsaWarning):
            return jaxgsa.pawn.analyze(
                problem, X, Y, n_bootstrap=30, key=0, on_invalid="propagate", verbose=False
            )

    got = analyze()
    assert calls
    monkeypatch.setattr(_analyze, "_MIN_HOST_OUTPUTS", 10**9)
    want = analyze()
    assert len(calls) == 1
    for name in ("pawn", "pawn_conf"):
        a, b = np.asarray(getattr(got, name)), np.asarray(getattr(want, name))
        assert np.isnan(a[..., :2, :]).all() and np.isfinite(a[..., 2:, :]).all()
        np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize(
    "dtype, scale",
    [("float32", 1e-40), ("float32", 1e-37), ("float64", 1e-310), ("float16", 1e-6)],
)
def test_outputs_near_the_smallest_normal_number(dtype, scale, monkeypatch):
    """The compiled programs read a value below that number as 0, and so must NumPy."""
    rng = np.random.default_rng(0)
    bins, Y = rng.integers(0, 5, (400, 3)), rng.random((400, 2)) * scale
    with jax.enable_x64(True):
        Y = Y.astype(dtype)
        got = _bootstrap(bins, Y, "median", monkeypatch, host=True)
        want = _bootstrap(bins, Y, "median", monkeypatch, host=False)
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert (got == 0).all() == (scale in (1e-40, 1e-310))


def test_few_outputs_share_the_threads_only_with_enough_resamples(monkeypatch):
    monkeypatch.setattr(_resample, "usable_cpus", lambda: 4)
    monkeypatch.setattr(_resample, "worker_count", lambda size, tasks: tasks)
    shape = (500, 100, 2)
    assert _resample.layout(shape, 10, 20, None) == (20, 4, 2, False)
    assert _resample.layout(shape, 10, 48, None) == (16, 4, 2, True)
    assert _resample.layout(shape, 10, 200, None) == (50, 4, 2, True)
    assert _resample.layout(shape, 10, 200, 1) == (200, 4, 1, False)


@pytest.mark.verbose_output
@pytest.mark.parametrize("chunk", [None, 2])
def test_the_summary_reports_the_split_width(chunk, capsys, monkeypatch):
    """When resamples take the threads, one output runs at a time."""
    monkeypatch.setattr(_resample, "usable_cpus", lambda: 4)
    monkeypatch.setattr(_resample, "worker_count", lambda size, tasks: 4)
    problem = jaxgsa.Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0)})
    rng = np.random.default_rng(0)
    X = rng.random((200, 2))
    Y = X[:, :1] + rng.random((200, 2))
    jaxgsa.pawn.analyze(problem, X, Y, n_bootstrap=48, key=0, slice_chunk_size=chunk)
    out = capsys.readouterr().out
    assert "slice_chunk_size: 1 (threads share the resamples)" in out


@pytest.mark.verbose_output
@pytest.mark.parametrize(
    "chunk, text", [(2, "2 (user-set)"), (9, "3 (user-set)"), (None, "(one output per thread)")]
)
def test_the_summary_names_the_outputs_that_run_together(chunk, text, capsys):
    problem = jaxgsa.Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0)})
    rng = np.random.default_rng(0)
    X = rng.random((200, 2))
    Y = X[:, :1] + rng.random((200, 3))
    jaxgsa.pawn.analyze(problem, X, Y, n_bootstrap=5, key=0, slice_chunk_size=chunk)
    out = capsys.readouterr().out
    assert "slice_chunk_size: " in out and text in out
