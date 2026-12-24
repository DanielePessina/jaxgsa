# jaxgsa-blood

This package is a part of [jaxgsa](https://github.com/DanielePessina/jaxgsa), a library for global
sensitivity analysis. Do not install it by itself. Install jaxgsa with its compiled engine:

```sh
uv add "jaxgsa[blood]"      # or: pip install "jaxgsa[blood]"
```

It holds compiled CPU kernels, written in [Blood](https://github.com/anomalyco/blood). This is a
beta: numbers are tested against jaxgsa's own kernels, but the options and the interface can still
change.

```python
result = jaxgsa.borgonovo.analyze(problem, X, Y, engine="blood")
```

The ready-built wheels need no compiler. The default stays `engine="jax"`. The result has the
same fields with both engines. Some options exist only with `engine="jax"` and raise an error here;
the docstring of each `analyze` lists them. This engine has no gradients and does not use a GPU.

The warnings are the same, with one kind of exception: a warning about lost digits appears only for
the engine that loses them. For example, on float32 outputs near 1e20 `engine="jax"` can give NaN
where this engine gives values.

## Platforms

| Platform | Needs |
|---|---|
| macOS on Apple silicon | macOS 11 (tested on macOS 15 only) |
| Linux on x86-64 | glibc 2.27, and a processor with AVX2 (Intel Haswell, AMD Zen or newer) |
| Linux on arm64 | glibc 2.27, and Armv8.2 with dot product (not a Raspberry Pi 4) |

There are no wheels for Windows, Intel Macs or Alpine Linux. There, `engine="blood"` raises an
error that says so. It never changes to JAX by itself.

## Methods

Sobol indices, Borgonovo, PCE and HDMR bootstraps, HSIC, VKOGA, optimal transport, rank and PAWN.
Sobol, Borgonovo and PCE run in float32 or float64, as your outputs do. The others always calculate
in float64. Sobol bootstrap intervals use another random generator than jaxgsa, so they agree
statistically and not digit by digit.

### Known limit: VKOGA predictions from float32 data

With float32 data and a small `gamma`, given or chosen by cross-validation, `result.predict` can be
much worse with `engine="blood"` than with `engine="jax"`. In one test at `gamma=0.05` its error was
7.1 instead of 0.16. The fit runs in float64 and gets large coefficients, and `predict` then loses
their digits in float32. `result.rmse` and the single-precision warning show this. The indices are
not affected. Float64 data avoids it.

## Development

Nobody needs this folder to work on jaxgsa. To change the kernels you need:

1. [Blood](https://github.com/anomalyco/blood) 0.0.19 in `~/.blood` or on `PATH`
2. clang 16 or newer (on a Mac, Xcode's command line tools)
3. [uv](https://docs.astral.sh/uv/)

```sh
uv run --script build.py                 # library and wheel for this computer
uv run --script build.py linux-x86_64    # or macos-arm64, linux-arm64; Linux wheels build on a Mac too
```

Then, from the jaxgsa folder, install the wheel and run both sets of tests:

```sh
uv pip install engines/blood/dist/jaxgsa_blood-*macosx*.whl
uv run --no-sync pytest engines/blood/tests -c engines/blood/pytest.ini
uv run --no-sync pytest tests/test_*_blood.py
uv run --no-sync python engines/blood/bench/compare.py    # times and differences of both engines
```

| Path | Contents |
|---|---|
| `kernels/rows.blood`, `point.blood`, `boot.blood` | Vector loops, Sobol estimates and bootstrap |
| `kernels/kde.blood`, `borgonovo.blood` | Densities on an even grid, delta and S1 |
| `kernels/pce.blood`, `blas.blood` | PCE refits by Cholesky, and the BLAS and LAPACK calls |
| `kernels/hdmr.blood` | Order-2 HDMR refits from one Gram matrix per resample |
| `kernels/hsic.blood` | HSIC from compressed kernels, permutation counts, total indices |
| `kernels/vkoga.blood` | Choice of centres, ridge solves, evaluation of the surrogate |
| `kernels/ot.blood` | Sinkhorn iterations, damped Newton steps, decreasing `epsilon` |
| `kernels/rank.blood`, `pawn.blood` | One pass over the sorted sample per resample |
| `src/jaxgsa_blood/__init__.py` | The NumPy functions that jaxgsa calls |
| `build.py`, `linux_cc.sh`, `hatch_build.py` | Library, float32 kernels, Linux linker, wheel tag |

If a function in `__init__.py` is new, or its arguments or result change, raise three numbers
together: `JAXGSA_INTERFACE` there, `INTERFACE` in `src/jaxgsa/_core/engines.py`, and the second
part of the version in `pyproject.toml`. Interface 1 is version 0.1.*. A test checks this.

There is no source distribution, because pip would try to compile it on platforms without a wheel.

To publish a version, push the tag `blood-v` plus the version. `publish-blood.yml` builds and tests all
wheels, waits for an approval and uploads them. If a new jaxgsa needs that version, publish this
package first.

## Licences

The kernels have jaxgsa's licence. The library contains parts of Blood's standard library, and a
Linux wheel also carries OpenBLAS (with LAPACK and the GCC runtime library) and small parts of Zig.
`build.py` puts their licences in the wheel.
