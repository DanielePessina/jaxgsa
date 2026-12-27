"""What every method promises with the compiled engine: its own draws, and no compilation.

The other ``*_engine.py`` files compare the compiled engine with JAX on the same
resamples.
"""

import sys
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

import jaxgsa

PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
SMALL: dict[str, Any] = {"gamma": 5.0, "ridge": 1e-4, "max_centers": 30, "n_folds": 3}
SMALL |= {"n_outer": 32, "n_inner": 16, "n_variance": 256}
JOINT: dict[str, Any] = {"mode": "multivariate", "epsilon": 0.1}

# A name, the module, its options, and the fields with intervals.
METHODS: dict[str, tuple[str, dict[str, Any], tuple[str, ...]]] = {
    "sobol": ("sobol", {}, ("S1", "ST")),
    "morris": ("morris", {}, ("mu", "mu_star", "sigma")),
    "morris-scaled": ("morris", {"standardize_outputs": True}, ("mu", "mu_star", "sigma")),
    "efast": ("efast", {}, ()),
    "kucherenko": ("kucherenko", {}, ("S1", "ST")),
    "borgonovo": ("borgonovo", {}, ("delta", "S1")),
    "dgsm": ("dgsm", {}, ("nu", "mu", "upper_bound", "lower_bound")),
    "pawn": ("pawn", {}, ("pawn",)),
    "rank": ("rank", {}, ("S1",)),
    "pce": ("pce", {}, ("S1", "ST")),
    "hdmr": ("hdmr", {}, ("S", "ST")),
    "hdmr-1": ("hdmr", {"order": 1}, ("S", "ST")),
    "shapley": ("shapley", {}, ("Sh", "S1")),
    "shapley-hdmr": ("shapley", {"backend": "hdmr"}, ("Sh", "S1")),
    "ot": ("optimal_transport", {}, ("ot",)),
    "ot-joint": ("optimal_transport", JOINT, ("ot",)),
    "vkoga": ("vkoga", SMALL, ("S_TC",)),
    "hsic": ("hsic", {}, ()),
}

# The settings of the JAX engine that a compiled engine refuses, where they are not one.
SETTINGS = {
    "dgsm": ("batch_size",),
    "hdmr": ("batch_size", "slice_chunk_size"),
    "hsic": (),
    "morris": ("slice_chunk_size", "resample_chunk_size"),
    "optimal_transport": (),
    "pce": ("batch_size",),
    "shapley": ("batch_size",),
    "vkoga": ("batch_size",),
}

RANDOM = [name for name in METHODS if name != "efast"]


def _data(method: str, n: int = 256) -> tuple[tuple[Any, ...], np.ndarray]:
    """Return the first arguments of ``analyze`` and two outputs."""
    rng = np.random.default_rng(0)
    if method in ("sobol", "morris", "efast", "kucherenko"):
        design = getattr(jaxgsa, method).sample(PROBLEM, n, seed=0, verbose=False)
        first, X = (design,), np.asarray(design.samples)
    else:
        X = rng.random((n, 3))
        first = (PROBLEM, X)
    Y = np.stack([np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2], X[:, 2] - X[:, 0] ** 2], axis=1)
    return first, Y + 0.1 * rng.normal(size=Y.shape)


def _slopes(X: np.ndarray) -> np.ndarray:
    """Return the derivatives of the outputs of ``_data``, without its noise."""
    one = np.ones(len(X))
    first = [3 * np.cos(3 * X[:, 0]), X[:, 2], X[:, 1]]
    return np.stack([np.stack(first, axis=1), np.stack([-2 * X[:, 0], 0 * one, one], axis=1)], 1)


def _analyze(name: str, engine: str, count: int = 0, Y: Any = None, **kwargs: Any):
    method, options, _ = METHODS[name]
    first, outputs = _data(method)
    if method == "dgsm":
        options = options | {"dfdx": _slopes(first[1])}
    size = {"n_perms": count or 20} if method == "hsic" else {"n_bootstrap": count}
    kwargs = {"key": 3, "verbose": False} | options | size | kwargs
    if method == "efast":
        kwargs = {name: kwargs[name] for name in kwargs if name not in ("key", "n_bootstrap")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module = getattr(jaxgsa, method)
        return module.analyze(*first, outputs if Y is None else Y, engine=engine, **kwargs)


def _randomized(name: str) -> tuple[str, ...]:
    """Return the fields of a result that depend on its draws."""
    return tuple(f"{f}_conf" for f in METHODS[name][2]) or ("p_values",)


_compiled: list[str] = []


def _listen(event: str, duration_secs: float, **_: Any) -> None:
    # Tracing, lowering and compiling each report one.
    if event.startswith("/jax/core/compile/"):
        _compiled.append(event)


jax.monitoring.register_event_duration_secs_listener(_listen)


def _count_compiles(run: Any) -> int:
    """Return how many times JAX traces, lowers or compiles a program for ``run()``."""
    jax.clear_caches()
    _compiled.clear()
    run()
    return len(_compiled)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("x64", [False, True])
def test_nothing_is_compiled(compiled_engine, name, x64):
    with jax.enable_x64(x64):
        assert _count_compiles(lambda: _analyze(name, compiled_engine, count=5)) == 0


def test_the_count_sees_a_compilation():
    assert _count_compiles(lambda: _analyze("pawn", "jax")) > 0


@pytest.mark.parametrize("name", ["pawn", "pce", "ot"])
def test_nothing_is_compiled_for_a_jax_key_or_irregular_outputs(compiled_engine, name):
    _, Y = _data(METHODS[name][0])
    irregular = {"a": ([0.0], Y[:, :1]), "b": ([0.0, 1.0], Y)}
    key = jax.random.key(3)

    def run():
        _analyze(name, compiled_engine, count=5, key=key)
        _analyze(name, compiled_engine, count=5, key=key, Y=irregular)

    assert _count_compiles(run) == 0


@pytest.mark.parametrize("name", ["morris", "sobol", "kucherenko", "pawn", "pce", "dgsm"])
def test_nothing_is_compiled_when_rows_are_dropped(compiled_engine, name):
    _, Y = _data(METHODS[name][0])
    Y[5, 0] = np.nan
    assert (
        _count_compiles(lambda: _analyze(name, compiled_engine, count=5, Y=Y, on_invalid="drop"))
        == 0
    )


@pytest.mark.parametrize("name", ["rank", "efast", "kucherenko", "pawn", "ot", "ot-joint"])
@pytest.mark.parametrize("dtype", ["int32", "bool"])
def test_whole_number_outputs_give_the_result_type_of_jax(compiled_engine, name, dtype):
    _, Y = _data(METHODS[name][0])
    counts = np.round(10 * (Y - Y.mean(axis=0)))
    Y = counts > 0 if dtype == "bool" else counts.astype(dtype)
    field = {"efast": "ST", "kucherenko": "ST", "pawn": "pawn", "rank": "S1"}.get(name, "ot")
    choices = [{}, {"standardize_outputs": False}] if name == "ot-joint" else [{}]
    with jax.enable_x64(True):
        for options in choices:
            a, b = (
                getattr(_analyze(name, e, Y=Y, **options), field) for e in ("jax", compiled_engine)
            )
            assert a.dtype == b.dtype


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("key", [-1, 2**32 + 5, 2**63 - 1])
def test_an_integer_key_gives_the_same_draws_as_jax_random_key(compiled_engine, key, x64):
    """The documented rule holds for negative and wide integers in both precisions.

    The same seed draws the same rows, so the intervals can be compared exactly.
    """
    with jax.enable_x64(x64):
        by_int = _analyze("pawn", compiled_engine, count=4, key=key, keep_replicates=True)
        by_key = _analyze(
            "pawn", compiled_engine, count=4, key=jax.random.key(key), keep_replicates=True
        )
    np.testing.assert_array_equal(np.asarray(by_int.pawn_conf), np.asarray(by_key.pawn_conf))


@pytest.mark.parametrize("key", [2**63, -(2**63) - 1])
def test_an_integer_key_too_wide_for_jax_raises_the_same_error(compiled_engine, key):
    with pytest.raises(Exception) as expected:
        jax.random.key(key)
    with pytest.raises(type(expected.value)) as got:
        _analyze("pawn", compiled_engine, count=2, key=key)
    assert str(got.value) == str(expected.value)


@pytest.mark.parametrize("name", RANDOM)
def test_a_key_sets_the_draws(compiled_engine, name):
    keys = (3, jax.random.key(3), np.int64(3), 4)
    # The p-values are fractions of the count, and they are all near 0 for the outputs of _data.
    noise = np.random.default_rng(5).normal(size=(256, 2)) if name == "hsic" else None
    count = 200 if name == "hsic" else 8
    same, by_key, by_numpy, other = (
        _analyze(name, compiled_engine, count=count, Y=noise, key=k) for k in keys
    )
    for field in _randomized(name):
        want = np.asarray(getattr(same, field))
        for result in (by_key, by_numpy):
            np.testing.assert_allclose(getattr(result, field), want, rtol=1e-6, atol=1e-7)
        assert not np.allclose(getattr(other, field), want, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "name", ["morris", "kucherenko", "borgonovo", "dgsm", "pawn", "rank", "ot", "hsic"]
)
def test_the_memory_budget_does_not_change_the_draws(compiled_engine, name):
    with jax.enable_x64(True):
        want = _analyze(name, compiled_engine, count=8)
        before = jaxgsa.config.get_memory_budget(unit="b")
        try:
            jaxgsa.config.set_memory_budget(20_000, unit="b")
            got = _analyze(name, compiled_engine, count=8)
        finally:
            jaxgsa.config.set_memory_budget(before, unit="b")
    for field in _randomized(name):
        np.testing.assert_allclose(getattr(got, field), getattr(want, field), atol=1e-10)


# HSIC has no intervals, and Sobol with a compiled engine does not keep its draws.
@pytest.mark.parametrize("name", [name for name in RANDOM if name not in ("hsic", "sobol")])
def test_the_bootstrap_draws_have_the_distribution_of_the_jax_draws(compiled_engine, name):
    """The other files compare the intervals that both engines read off the same draws."""
    count = 60 if name in ("vkoga", "ot-joint") else 1000
    with jax.enable_x64(True):
        runs = [
            _analyze(name, e, count=count, keep_replicates=True) for e in ("jax", compiled_engine)
        ]
    for field in METHODS[name][2]:
        a, b = (np.asarray(run.ci.replicates[field]).reshape(count, -1) for run in runs)
        assert stats.ks_2samp(a, b).pvalue.min() > 1e-4, field


def test_the_p_values_agree_with_other_permutations(compiled_engine):
    count = 1000
    Y = np.random.default_rng(5).normal(size=(256, 4))
    with jax.enable_x64(True):
        a, b = (
            np.asarray(_analyze("hsic", engine, count=count, Y=jnp.asarray(Y)).p_values)
            for engine in ("jax", compiled_engine)
        )
    assert a.max() > 0.3
    error = np.sqrt(2 * np.maximum(a * (1 - a), 1 / count) / count)
    assert np.all(np.abs(a - b) <= 5 * error)


def _check_engine(result: Any, engine: str) -> None:
    assert result.engine == engine
    assert result.to_dataset().attrs["engine"] == engine
    assert f"engine={engine!r}" in repr(result)


@pytest.mark.parametrize("name", METHODS)
def test_a_result_records_its_engine(compiled_engine, name):
    _check_engine(_analyze(name, compiled_engine), compiled_engine)


@pytest.mark.parametrize("name", METHODS)
def test_a_result_of_jax_records_jax(name):
    _check_engine(_analyze(name, "jax"), "jax")


@pytest.mark.verbose_output
@pytest.mark.parametrize("name", METHODS)
def test_the_summary_names_the_engine(compiled_engine, name, capsys):
    _analyze(name, compiled_engine, verbose=True)
    assert f"engine: {compiled_engine}" in capsys.readouterr().out


@pytest.mark.parametrize("name", METHODS)
def test_the_engine_argument_is_checked(monkeypatch, name):
    """This needs no compiled engine."""
    with pytest.raises(ValueError, match="engine must be one of"):
        _analyze(name, "cuda")
    options = SETTINGS.get(METHODS[name][0], ("slice_chunk_size",))
    for option in options:
        with pytest.raises(ValueError, match=f"engine='rust' does not support.*{option}"):
            _analyze(name, "rust", **{option: 2})
    monkeypatch.setitem(sys.modules, "jaxgsa._engines.rust", None)
    with pytest.raises(ImportError, match=rf"jaxgsa\.{METHODS[name][0]}.*no compiled engine"):
        _analyze(name, "rust")
