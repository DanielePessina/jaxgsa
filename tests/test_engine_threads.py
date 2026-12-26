"""Both compiled engines in one process: same draws, same results, and calls from many threads."""

import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jax
import numpy as np
import pytest
from _blood_support import AVAILABLE
from test_blood_draws import METHODS, _analyze, _data, _randomized

import jaxgsa
from jaxgsa._core.engines import COMPILED_ENGINES

_ABSENT = [name for name in COMPILED_ENGINES if name not in AVAILABLE]
pytestmark = pytest.mark.skipif(
    bool(_ABSENT), reason=f"needs every compiled engine, and here is no {' and no '.join(_ABSENT)}"
)


def _same(a: Any, b: Any, atol: float = 1e-10) -> None:
    """Compare nested results: whole numbers and flags exactly, other numbers within ``atol``."""
    if isinstance(a, tuple | list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y, atol)
        return
    if a is None or b is None:
        assert a is b
        return
    a, b = np.asarray(a), np.asarray(b)
    assert (a.shape, a.dtype) == (b.shape, b.dtype)
    if a.dtype.kind == "f":
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)
    else:
        np.testing.assert_array_equal(a, b)


def test_each_engine_has_its_own_module_and_library():
    modules = [AVAILABLE[name] for name in COMPILED_ENGINES]
    assert [module.ENGINE for module in modules] == list(COMPILED_ENGINES)
    for values in (
        [id(module) for module in modules],
        [module._LIB._handle for module in modules],
        [module._LIBRARY for module in modules],
    ):
        assert len(set(values)) == len(modules)


@pytest.mark.parametrize("seed", [0, 3, 2**32 + 5, 2**64 - 1])
def test_a_seed_gives_the_same_draws(seed):
    blood, rust = AVAILABLE["blood"], AVAILABLE["rust"]
    for options in (
        {},
        {"first": 7},
        {"shuffled": True},
        {"shuffled": True, "keep": 20},
        {"shuffled": True, "keep": 20, "first": 7},
    ):
        _same(blood.draw_rows(seed, 30, 101, **options), rust.draw_rows(seed, 30, 101, **options))
    assert blood.split_seed(seed, 50) == rust.split_seed(seed, 50)


@pytest.mark.parametrize("name", METHODS)
def test_a_key_gives_the_same_result(name):
    method, _, fields = METHODS[name]
    keep = {"keep_replicates": True} if method not in ("hsic", "sobol", "efast") else {}
    with jax.enable_x64(True):
        a, b = (_analyze(name, engine, count=12, **keep) for engine in ("blood", "rust"))
    assert (a.engine, b.engine) == ("blood", "rust")
    if method == "efast":
        names = ("S1", "ST")
    elif method == "hsic":
        names = ("R2", "T", "p_values")
    else:
        names = (*fields, *_randomized(name))
    # The multivariate transport solver iterates until its tolerance, 1e-6 or less.
    atol = 1e-6 if name == "ot-joint" else 1e-8
    for field in names:
        _same(getattr(a, field), getattr(b, field), atol)
    if keep:
        for field, draws in a.ci.replicates.items():
            _same(draws, b.ci.replicates[field], atol)


def _tasks() -> list[Any]:
    """Return calls of the kernels and of ``analyze``, for each engine in turn."""
    rng = np.random.default_rng(0)
    X = rng.random((300, 3))
    sobol = rng.normal(size=(64 * 5, 2))  # 64 base points and 3 inputs
    _, Y = _data("pawn")
    rows = rng.integers(0, 300, (4, 300)).astype(np.int32)
    calls = [
        lambda gb: gb.scan(sobol),
        lambda gb: gb.point(sobol, 3),
        lambda gb: gb.bootstrap(sobol, 3, n_bootstrap=50),
        lambda gb: gb.draw_rows(5, 40, 300, shuffled=True),
        lambda gb: gb.classes(X, rows, 7),
    ]

    def analyze(engine: str, method: str, fields: tuple[str, ...]):
        module, first = getattr(jaxgsa, method), _data(method)[0]

        def run():
            options = {"n_bootstrap": 10, "key": 1, "verbose": False}
            result = module.analyze(*first, Y, engine=engine, **options)
            assert result.engine == engine
            return [getattr(result, field) for field in fields]

        return run

    tasks: list[Any] = []
    for call in calls:
        tasks += [lambda call=call, gb=gb: call(gb) for gb in AVAILABLE.values()]
    for method, fields in (
        ("pawn", ("pawn", "pawn_conf")),
        ("rank", ("S1", "S1_conf")),
        ("pce", ("S1", "ST", "ST_conf")),
    ):
        tasks += [analyze(engine, method, fields) for engine in AVAILABLE]
    return tasks


def test_calls_from_many_threads_give_the_results_of_single_calls():
    """Every task runs at the same time as the others, blood and rust in turn."""
    tasks = _tasks()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = [task() for task in tasks]
        start = threading.Barrier(len(tasks))

        def run(task):
            start.wait(timeout=60)
            return task()

        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            for _ in range(50):
                for got, want in zip(pool.map(run, tasks), alone, strict=True):
                    _same(got, want, 1e-6)
