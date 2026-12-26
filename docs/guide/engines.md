# Compiled engine (experimental)

jaxgsa runs its kernels in JAX. Twelve methods can also use compiled CPU kernels,
written in [Blood](https://github.com/anomalyco/blood). You change one keyword.
The data, the checks and the result object stay the same.

The engine is experimental: the keyword and its options can still change.

## Platforms

The engine comes with jaxgsa on these platforms. You install nothing more and
need no compiler.

| Platform | Needs |
|---|---|
| macOS on Apple silicon | macOS 15 |
| Linux on x86-64 | glibc 2.27, and a processor with AVX2 (Intel Haswell, AMD Zen or newer) |
| Linux on arm64 | glibc 2.27, and Armv8.2 with dot product (not a Raspberry Pi 4) |

On other systems, such as Windows, and after an installation from source,
jaxgsa comes without a compiled engine. Everything else works the same there.

## Use

```python
import jaxgsa
from jaxgsa.benchmarks.ishigami import PROBLEM, evaluate

X = jaxgsa.sampling.monte_carlo(PROBLEM, 2000, seed=0)
Y = evaluate(X)
result = jaxgsa.borgonovo.analyze(
    PROBLEM, X, Y, n_bootstrap=100, key=0, engine="blood", verbose=False
)
```

`engine="jax"` is the default. If this installation has no compiled engine, or
the engine does not load on this computer, `engine="blood"` raises an
`ImportError` that says so. It never changes to JAX by itself. `import jaxgsa`
loads the engine if it can, which takes a few milliseconds. If it cannot, the
import still works and gives no message.

## Interrupts and threads

A compiled kernel does not check for Ctrl-C while it runs. Ctrl-C takes effect
when the running kernel ends, and one kernel can take up to the full run time.

`RAYON_NUM_THREADS` limits the number of threads of the Rust engine. Set it to
a whole number from 1 on before you start Python, for example
`RAYON_NUM_THREADS=4 python script.py`. You can also set it in Python, before
the first call with `engine="rust"`. A later change has no effect. Without it,
the engine uses the available CPUs. On macOS, Apple's linear algebra library
can start more threads. `VECLIB_MAXIMUM_THREADS=1` limits those.

A process that was forked after its parent used the engine cannot use it, and
raises a `RuntimeError`. With `multiprocessing`, start the processes with the
`"spawn"` method.

## What the engine runs

Each method runs its checks, fits, estimates, random draws and intervals in the
engine or in NumPy. The call compiles nothing in JAX, so the first call is
almost as fast as the next one.

| Method | Not supported |
|---|---|
| `sobol` | Estimators other than `"saltelli-jansen"`, `ci_method="gaussian"`, `keep_replicates`, `slice_chunk_size` |
| `morris` | `slice_chunk_size`, `resample_chunk_size` |
| `efast` | `slice_chunk_size` |
| `borgonovo` | `slice_chunk_size` |
| `pce` | `batch_size`, and fits that need row batches to stay in the memory budget |
| `hdmr` | `batch_size`, `slice_chunk_size`. With `order=2`: fewer rows than `(n_intervals + 3)**2` per pair, and fits above a quarter of the memory budget |
| `shapley` | As in `pce` or `hdmr`, by backend |
| `hsic` | |
| `vkoga` | `batch_size`, `greedy_update="incremental"` |
| `optimal_transport` | |
| `rank` | `slice_chunk_size` |
| `pawn` | `slice_chunk_size` |

JAX still runs in two rare cases: `hdmr` fits that the engine cannot
factorize, and `predict` on a result.

An option that is not supported raises an error.

The engine runs on the CPU only. It does not use a GPU and has no gradients.
Functions such as `jaxgsa.sobol.indices`, which you can differentiate, always
use JAX.

## Differences in the numbers

With float64 data, the estimates of both engines agree to rounding, with two
exceptions. `optimal_transport` in the modes `"multivariate"` and
`"trajectory"` solves by iteration: both solvers stop at `tol`, so converged
indices agree to about `tol`, and the engine can converge where the JAX solver
reaches `max_iter`. `vkoga` indices differed by between 2e-5 and 1e-4 in the
cases measured. With float32 data, `vkoga` can differ more, because the Blood
engine fits in float64 and the JAX engine fits in float32: at `gamma=0.2` one
index was 0.304 against 0.356.

Each engine has its own random generator. For one `key`, the two engines draw
different resamples and permutations. So confidence intervals, the p-values of
`hsic` and `ot_dummy` agree statistically, not digit by digit. With one engine,
the same `key` always gives the same result. `efast` draws nothing.

`sobol`, `borgonovo`, `pce` and `shapley` with `backend="pce"` calculate in the
precision of your outputs. The other methods calculate in float64 in the engine,
also for float32 data.

### Known limit: VKOGA predictions inside `jit` and `grad`

After a fit of float32 data with `engine="blood"`, `result.predict` works in
float64 and returns float32. Inside `jax.jit` or `jax.grad` it works in float32.
With a small `gamma`, given or chosen by cross-validation, it can then be much
worse than `result.rmse` says. In one test at `gamma=0.05` its error was 7.1,
against 0.16 with `engine="jax"`. The indices are not affected. Float64 data
avoids it.

## Rust engine (experimental)

A second set of compiled kernels, written in Rust, is also available. Select it
with `engine="rust"`. It runs the same twelve methods and refuses the same
options as `engine="blood"`. For one `key`, both compiled engines draw the same
resamples and permutations.

The wheels on PyPI for these platforms contain it, so you install nothing more:

| Platform | Needs |
|---|---|
| macOS on Apple silicon | macOS 15 |
| Linux on x86-64 | glibc 2.27, and a processor with AVX2 (Intel Haswell, AMD Zen or newer) |
| Linux on arm64 | glibc 2.27, and Armv8.2 with dot product (not a Raspberry Pi 4) |
| Windows on x86-64 | A processor with AVX2 (Intel Haswell, AMD Zen or newer) |

Elsewhere, and after an installation from source, `engine="rust"` raises an
`ImportError`. In a source checkout with Rust installed, you can build it:

```bash
uv run --script engines/rust/build.py
```
