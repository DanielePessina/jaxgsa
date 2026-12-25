# Compiled engine (experimental)

jaxgsa runs its kernels in JAX. Ten methods can also use compiled CPU kernels,
written in [Blood](https://github.com/anomalyco/blood). You change one keyword.
The data, the checks and the result object stay the same.

The engine is experimental: the keyword and its options can still change.

## Platforms

The engine comes with jaxgsa on these platforms. You install nothing more and
need no compiler.

| Platform | Needs |
|---|---|
| macOS on Apple silicon | macOS 11. It is tested on macOS 15 only |
| Linux on x86-64 | glibc 2.27, and a processor with AVX2 (Intel Haswell, AMD Zen or newer) |
| Linux on arm64 | glibc 2.27, and Armv8.2 with dot product (not a Raspberry Pi 4) |

On other systems, such as Windows, and after an installation from source,
jaxgsa has no compiled engine. Everything else works the same there.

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
`ImportError` that says so. It never changes to JAX by itself. jaxgsa loads the
engine only when you use it.

## What the engine runs

| Method | Runs in the engine | Not supported |
|---|---|---|
| `sobol` | Point estimates and bootstrap | Estimators other than `"saltelli-jansen"`, `ci_method="gaussian"`, `keep_replicates`, `slice_chunk_size` |
| `borgonovo` | Everything after the input checks | `slice_chunk_size` |
| `pce` | The bootstrap. The fit stays in JAX | Calls without a bootstrap, `batch_size`, fits that need row batches to stay in the memory budget |
| `hdmr` | The bootstrap. The first fit stays in JAX | Calls without a bootstrap, `batch_size`, `slice_chunk_size`. With `order=2`: fewer rows than `(n_intervals + 3)**2` per pair, and fits above a quarter of the memory budget |
| `shapley` | The bootstrap, with both backends. The first fit stays in JAX | As in `pce` or `hdmr`, by backend |
| `hsic` | Indices and permutation test | |
| `vkoga` | Cross-validation, fit and surrogate evaluations | `batch_size`, `greedy_update="incremental"` |
| `optimal_transport` | The transport costs in all three modes | |
| `rank` | Estimates and subsamples | `slice_chunk_size` |
| `pawn` | Statistics and resamples | `slice_chunk_size` |

An option that is not supported raises an error.

The engine runs on the CPU only. It does not use a GPU and has no gradients. Functions such as
`jaxgsa.sobol.indices`, which you can differentiate, always use JAX.

## Differences in the numbers

Both engines get the same random draws from your `key`, so results agree to
rounding. There are two exceptions:

- `sobol` with a bootstrap: the engine has its own random generator. The point
  estimates agree to rounding. The intervals agree statistically.
- `optimal_transport` in the modes `"multivariate"` and `"trajectory"`: both
  solvers stop at `tol`, so converged indices agree to about `tol`. The engine can converge where the JAX solver reaches `max_iter`.

`sobol`, `borgonovo`, `pce` and `shapley` with `backend="pce"` calculate in the
precision of your outputs. The other methods calculate in float64 in the engine, also for float32 data.

### Known limit: VKOGA predictions inside `jit` and `grad`

After a fit of float32 data with `engine="blood"`, `result.predict` works in
float64 and returns float32. Inside `jax.jit` or `jax.grad` it works in float32.
With a small `gamma`, given or chosen by cross-validation, it can then be much
worse than `result.rmse` says. In one test at `gamma=0.05` its error was 7.1,
against 0.16 with `engine="jax"`. The indices are not affected. Float64 data
avoids it.
