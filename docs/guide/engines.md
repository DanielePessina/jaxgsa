# Compiled engine (experimental)

An engine is the code that does the calculations of `analyze`. jaxgsa has two:

- **JAX** is the default. It covers every method, runs on a CPU, a GPU or a TPU,
  and gives derivatives. It compiles code on the first call.
- **Rust** covers every method, on the CPU. It is compiled already, so
  the first call is almost as fast as the next one.

You choose the engine with one keyword. The data, the checks and the result
object stay the same. The Rust engine is experimental: the keyword and its
options can still change.

## Platforms

The engine comes with jaxgsa on these platforms. You install nothing more and
need no compiler.

| Platform | Needs |
|---|---|
| macOS on Apple silicon | macOS 11 |
| Linux on x86-64 | glibc 2.27, and a processor with AVX2 (Intel Haswell, AMD Zen or newer) |
| Linux on arm64 | glibc 2.27, and Armv8.2 with dot product (not a Raspberry Pi 4) |
| Windows on x86-64 | A processor with AVX2 (Intel Haswell, AMD Zen or newer) |

On other systems, and after an installation from source,
jaxgsa comes without a compiled engine. Everything else works the same there.
In a source checkout with Rust installed, you can build the engine:

```bash
uv run --script engines/rust/build.py
```

## Use

```python
import jaxgsa
from jaxgsa.benchmarks.ishigami import PROBLEM, evaluate

X = jaxgsa.sampling.monte_carlo(PROBLEM, 2000, seed=0)
Y = evaluate(X)
result = jaxgsa.borgonovo.analyze(
    PROBLEM, X, Y, n_bootstrap=100, key=0, engine="rust", verbose=False
)
```

The [Rust example](/examples/rust-engine) runs one analysis on both engines and
compares the time and the numbers.

`engine="jax"` is the default. If this installation has no compiled engine, or
the engine does not load on this computer, `engine="rust"` raises an
`ImportError` that says so. It never changes to JAX by itself. `import jaxgsa`
loads the engine if it can, which takes a few milliseconds. If it cannot, the
import still works and gives no message.

## Speed

On an Apple M1 Pro with 4 threads, a first call was 4 to 146 times as fast with Rust
as with JAX, and a repeat call 1.2 to 7.4 times. These are averages per method over
example models, for twelve methods. `dgsm` and `kucherenko` were timed on their own
data: with 100 outputs, repeat calls are 1.9 to 6.1 times as fast. Rust is not faster in every case: joint `optimal_transport` with
4,096 outputs took 10.3 s with Rust and 3.4 s with JAX. The
[benchmarks](/guide/benchmarks) give all times.

## Interrupts and threads

A compiled kernel does not check for Ctrl-C while it runs. Ctrl-C takes effect
when the running kernel ends, and one kernel can take up to the full run time.

`RAYON_NUM_THREADS` limits the number of threads of the engine. Set it to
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
engine or in NumPy. The call compiles nothing in JAX.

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
| `kucherenko` | `slice_chunk_size` |
| `dgsm` | `batch_size` with given `dfdx` |

JAX still runs in three cases:

- `dgsm` with `fn=`: JAX differentiates your model. The engine does the rest.
- `hdmr` fits that the engine cannot factorize.
- `predict` on a result, except after a `vkoga` fit of float32 data.

An option that is not supported raises an error.

The engine runs on the CPU only. It does not use a GPU and has no gradients.
Functions such as `jaxgsa.sobol.indices`, which you can differentiate, always
use JAX.

## Differences in the numbers

With float64 data, the estimates of both engines agree to rounding, with two
exceptions. `optimal_transport` in the modes `"multivariate"` and
`"trajectory"` solves by iteration: both solvers stop at `tol`, so converged
indices agree to about `tol`, and the engine can converge where the JAX solver
reaches `max_iter`. `vkoga` can differ more, because rounding decides where its fit
stops adding centres. In rare cases two values of `gamma` score almost the same in
the search, and the engines choose different ones:

| `vkoga` in float64 | Largest difference of an index |
|---|---:|
| Automatic `gamma`, 70 random problems with 2 to 6 inputs and 40 to 500 rows: median | 2e-9 |
| The same problems, both engines chose the same `gamma` (69 of 70) | 4e-4 |
| The same problems, the engines chose different `gamma` (1 of 70) | 3e-3 |
| `gamma=1`, Ishigami, 1,024 rows | 4e-7 |
| `gamma=0.2`, the same data | 1e-4 |
| `gamma=0.05`, the same data | 9e-4 |

With float32 data, `vkoga` can differ much more, because the Rust engine fits in
float64 and the JAX engine fits in float32. On Ishigami with 512 rows and
`gamma=0.2`, one `S_TC` was 0.242 with JAX and 0.384 with Rust. With the automatic
`gamma`, the largest difference was 5e-4.

For a [list `Y`](/examples/irregular-outputs), `vkoga` draws different points in each engine, so its indices
agree only statistically.

Each engine has its own random generator. For one `key`, the two engines draw
different resamples and permutations. So confidence intervals, the p-values of
`hsic` and `ot_dummy` agree statistically, not digit by digit. With one engine,
the same `key` always gives the same result. `efast` draws nothing.

`sobol`, `borgonovo`, `pce` and `shapley` with `backend="pce"` calculate in the
precision of your outputs. The other methods calculate in float64 in the engine,
also for float32 data.

### Known limit: VKOGA predictions inside `jit` and `grad`

After a fit of float32 data with `engine="rust"`, `result.predict` works in
float64 and returns float32. Inside `jax.jit` or `jax.grad` it works in float32.
With a small `gamma`, given or chosen by cross-validation, it can then be much
worse than `result.rmse` says. On Ishigami with 512 rows and `gamma=0.05`, the
error inside `jit` was 16.4, against 2.6 outside it. With `engine="jax"` it was
2.8 in both cases. The indices are not affected. Float64 data avoids it.
