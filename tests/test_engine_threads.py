"""Calls of the compiled engine from many threads at the same time."""

import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from _engine_support import RUST, needs_rust
from test_engine_draws import _data

import jaxgsa


def _same(a: Any, b: Any) -> None:
    """Compare nested results: whole numbers and flags exactly, other numbers within 1e-6."""
    if isinstance(a, tuple | list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
        return
    if a is None or b is None:
        assert a is b
        return
    a, b = np.asarray(a), np.asarray(b)
    assert (a.shape, a.dtype) == (b.shape, b.dtype)
    if a.dtype.kind == "f":
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
    else:
        np.testing.assert_array_equal(a, b)


def _tasks() -> list[Any]:
    """Return calls of the kernels and of ``analyze``."""
    rng = np.random.default_rng(0)
    X = rng.random((300, 3))
    sobol = rng.normal(size=(64 * 5, 2))  # 64 base points and 3 inputs
    _, Y = _data("pawn")
    rows = rng.integers(0, 300, (4, 300)).astype(np.int32)

    def analyze(method: str, fields: tuple[str, ...]):
        module, first = getattr(jaxgsa, method), _data(method)[0]

        def run():
            options = {"n_bootstrap": 10, "key": 1, "verbose": False}
            result = module.analyze(*first, Y, engine="rust", **options)
            return [getattr(result, field) for field in fields]

        return run

    return [
        lambda: RUST.scan(sobol),
        lambda: RUST.point(sobol, 3),
        lambda: RUST.bootstrap(sobol, 3, n_bootstrap=50),
        lambda: RUST.draw_rows(5, 40, 300, shuffled=True),
        lambda: RUST.classes(X, rows, 7),
        analyze("pawn", ("pawn", "pawn_conf")),
        analyze("rank", ("S1", "S1_conf")),
        analyze("pce", ("S1", "ST", "ST_conf")),
    ]


@needs_rust
def test_calls_from_many_threads_give_the_results_of_single_calls():
    """Two copies of every task run at the same time."""
    tasks = 2 * _tasks()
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
                    _same(got, want)
