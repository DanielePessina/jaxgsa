# The compiled engine of jaxgsa

This folder holds the source of `engine="blood"`: compiled CPU kernels for jaxgsa, written in
[Blood](https://github.com/anomalyco/blood). The engine is experimental. It comes with jaxgsa's
wheels for macOS on Apple silicon and for Linux, so users install only jaxgsa.

```python
result = jaxgsa.borgonovo.analyze(problem, X, Y, engine="blood")
```

The default stays `engine="jax"`. The result has the
same fields with both engines. Some options exist only with `engine="jax"` and raise an error here;
the docstring of each `analyze` lists them. This engine has no gradients and does not use a GPU.

The warnings are the same, with one kind of exception: a warning about lost digits appears only for
the engine that loses them. For example, on float32 outputs near 1e20 `engine="jax"` can give NaN
where this engine gives values.

## Platforms

| Platform | Needs |
|---|---|
| macOS on Apple silicon | macOS 15 |
| Linux on x86-64 | glibc 2.27, and a processor with AVX2 (Intel Haswell, AMD Zen or newer) |
| Linux on arm64 | glibc 2.27, and Armv8.2 with dot product (not a Raspberry Pi 4) |

Other systems, such as Windows, get jaxgsa's pure Python wheel. So does everybody who installs from
source. There, `engine="blood"` raises an error that says so. It never changes to JAX by itself.

## Methods

Sobol indices, Morris, eFAST, Borgonovo, PCE and HDMR fits and bootstraps, Shapley effects from both, HSIC, VKOGA, optimal
transport, rank and PAWN.
Sobol, Borgonovo and PCE run in float32 or float64, as your outputs do. The others always calculate
in float64. The kernels have their own random generator, so intervals and p-values agree with
`engine="jax"` statistically and not digit by digit. A call compiles nothing in JAX.

### Known limit: VKOGA predictions inside `jit` and `grad`

The fit runs in float64 and gets large coefficients at a small `gamma`. The result keeps them in float64,
and `result.predict` uses them also for float32 data. Inside `jax.jit` or `jax.grad` the kernel cannot
run, and `predict` works in float32 there. It then loses most digits: in one test at `gamma=0.05` its
error was 7.1, against 0.16 with `engine="jax"`. The indices are not affected. Float64 data avoids it.

## Development

Nobody needs this folder to work on jaxgsa. To change the kernels you need:

1. [Blood](https://github.com/anomalyco/blood) 0.0.23 on `PATH` or in `~/.blood`
2. clang 16 or newer (on a Mac, Xcode's command line tools)
3. [uv](https://docs.astral.sh/uv/)

```sh
uv run --script build.py                 # library and jaxgsa wheel for this computer
uv run --script build.py linux-x86_64    # or macos-arm64, linux-arm64; Linux wheels build on a Mac too
```

The library goes to `src/jaxgsa/_engines/blood`, where git ignores it, and the wheel to `dist`. After a
build for this computer, `uv sync` in the jaxgsa folder uses the library. Run both sets of tests there:

```sh
uv run pytest engines/blood/tests -c engines/blood/pytest.ini
uv run pytest tests/test_*_blood.py
(cd engines/blood/kernels && blood test)        # unit tests of single functions
uv run python engines/blood/bench/compare.py    # times and differences of both engines
```

| Path | Contents |
|---|---|
| `kernels/rows.blood`, `point.blood`, `boot.blood` | Vector loops, Sobol estimates and bootstrap |
| `kernels/check.blood`, `classes.blood`, `draws.blood`, `summary.blood` | For all methods: finite rows and variances, classes of the inputs, random rows, intervals |
| `kernels/kde.blood`, `series.blood`, `borgonovo.blood` | Densities on an even grid, delta and S1 |
| `kernels/pce.blood`, `blas.blood` | PCE refits by Cholesky with their Shapley effects, and the BLAS and LAPACK calls |
| `kernels/pce_fit.blood` | The PCE design and its fit by QR, with the leave-one-out error |
| `kernels/hdmr.blood`, `hdmr_fit.blood` | Order-1 and order-2 HDMR refits from one Gram matrix per resample; the bases and the first fit |
| `kernels/hsic.blood` | HSIC from compressed kernels, permutation counts, total indices |
| `kernels/vkoga.blood` | Choice of centres, ridge solves, evaluation of the surrogate |
| `kernels/ot.blood` | Sinkhorn iterations, damped Newton steps, decreasing `epsilon` |
| `kernels/ot1d.blood` | Univariate transport: one pass over the sorted output per resample |
| `kernels/order.blood`, `rank.blood`, `pawn.blood` | Sorting rows; one pass over the sorted sample per resample |
| `../../src/jaxgsa/_engines/blood/__init__.py` | Binds the shared NumPy functions to this engine |
| `../../src/jaxgsa/_engines/_adapters.py` | The NumPy functions, shared with the Rust engine |
| `build.py`, `linux_cc.sh`, `hatch_build.py` | Library, float32 kernels, Linux linker, contents and tag of the wheel |

Without `build.py`, `uv build` gives the source distribution and the pure Python wheel, and neither
contains a library. `scripts/check_dist.py` checks the files of a release.

## In a browser

`web` holds the eight methods of the jaxgsa studio for a browser: Sobol, Borgonovo, PCE, Shapley
effects from the PCE fit, PAWN, Morris, eFAST and Kucherenko. They run in float64 on one thread. The
functions in `web/src/index.ts` have the names, arguments and results of the studio's own functions.
Only `analyzeKucherenko(y, nParams)` differs: it takes plain arrays. `analyzePceOutputs` fits many
outputs of one design together, which costs little more than one output.

The functions give the numbers of the Python package. They refuse categorical inputs, and the PCE fit
refuses inputs that depend on each other. They give no warnings: for PCE, `diagnostics` has the two
numbers that Python's warnings use, `pivotShare` and `ridgeSensitivity`.

```ts
await initBlood(new URL("jaxgsa_blood.wasm", import.meta.url));
const [first, second] = analyzePceOutputs(problem, x, [y1, y2], { order: 3 });
```

With the option `bootstrap: { resamples, seed, level }`, every function but `analyzeEfast` also returns
`conf`, a low and a high value per input for each index, and `droppedDraws`, the number of NaN draws
left out. PCE adds `weakDraws`, the number of draws whose fit was nearly singular. The estimates stay
the same. The rules are those of jaxgsa's percentile intervals: it draws rows, base points (Sobol,
Kucherenko) or trajectories (Morris), and PAWN's draws move to the estimate. The random numbers are not
those of jaxgsa, so the intervals agree statistically.

A call blocks its worker until it ends. The option `onDraws` is called after each batch with the number
of resamples finished so far, which the worker can post to the page. To stop a run, end the worker.

`web/wasm/jaxgsa_blood.wasm` is committed, so the studio needs no Blood. After a change in `kernels` or
`web/kernels`, build it again. CI does the same and fails if the file differs.

```sh
uv run --script web/build.py
(cd ../../web && npm ci)        # once: the test borrows Vite, Playwright and the studio's functions
node web/test/run.mjs           # compares with the studio and with pinned Python results, in Chrome
```

`web/kernels` holds what only the browser needs: small replacements for the BLAS and LAPACK routines,
the PCE fit and the three design methods. `web/build.py` takes the other kernels from `kernels`.

## Licences

The kernels have jaxgsa's licence. The library contains parts of Blood's standard library, and a
Linux wheel also carries OpenBLAS (with LAPACK and the GCC runtime library) and small parts of Zig.
`build.py` puts their licences in the wheel.
