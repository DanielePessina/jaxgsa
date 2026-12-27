---
description: Run a Sobol analysis with intervals on the JAX engine and on the compiled Rust engine, and compare the time and the indices.
---

# Compiled engine (Rust)

Every method can do its calculations in compiled Rust code. You add
`engine="rust"` to the call. This example runs one analysis on both engines and
compares the time and the numbers.

The Rust engine is experimental, and it comes with jaxgsa on macOS (Apple
silicon), Linux and Windows. The [engine guide](/guide/engines) lists the
platforms, the options that are not supported and the known limits.

The full script is [`examples/sobol_rust_engine.py`](https://github.com/danielepessina/jaxgsa/blob/master/examples/sobol_rust_engine.py),
run with `uv run examples/sobol_rust_engine.py`.

## The model

A drug is given once. Its concentration then falls at the rate `k`. The model
returns the concentration at 50 times, so one run gives 50 outputs. It is
ordinary NumPy code. The engine does not see your model, only its outputs.

```python
import time

import numpy as np

import jaxgsa

times = np.linspace(0.0, 5.0, 50)
problem = jaxgsa.Problem.from_dict(
    {"dose": (50.0, 150.0), "k": (0.1, 1.0), "volume": (5.0, 20.0)}
)


def concentration(X):
    dose, k, volume = np.asarray(X).T[:, :, None]
    return dose / volume * np.exp(-k * times)


design = jaxgsa.sobol.sample(problem, base_n=4096, seed=0, verbose=False)
Y = concentration(design.samples)  # shape (32768, 50)
```

## The same analysis on two engines

The loop calls `analyze` twice on each engine. Only the `engine` keyword
changes.

```python
results = {}
for engine in ("jax", "rust"):
    for call in ("first", "second"):
        start = time.perf_counter()
        result = jaxgsa.sobol.analyze(
            design, Y, n_bootstrap=1000, key=0, engine=engine, verbose=False
        )
        np.asarray(result.ST_conf)  # wait for the numbers
        elapsed = time.perf_counter() - start
        print(f"{engine:4s} {call:6s} call: {1e3 * elapsed:4.0f} ms")
    results[engine] = result
```

```
jax  first  call:  420 ms
jax  second call:   52 ms
rust first  call:   23 ms
rust second call:   22 ms
```

These times are from one Apple M1 Pro laptop. JAX compiles code in the first
call. Rust is compiled already, so its first call takes about as long as the
second. The [benchmarks](/guide/benchmarks) give times for all methods, and
the cases where Rust is not faster.

## The numbers

Both results have the same type, fields and shapes. `result.engine` says which
engine ran.

```python
for name in ("S1", "ST"):
    jax_values, rust_values = (np.asarray(getattr(r, name)) for r in results.values())
    print(f"largest difference in {name}: {np.abs(jax_values - rust_values).max():.0e}")

for engine, result in results.items():
    lower, upper = np.asarray(result.ST_conf)[:, -1]  # the last time
    print(engine)
    for i, name in enumerate(problem.names):
        print(f"  {name:6s} ST={result.ST[-1, i]:.4f}  [{lower[i]:.4f}, {upper[i]:.4f}]")
```

```
largest difference in S1: 2e-06
largest difference in ST: 4e-07
jax
  dose   ST=0.1197  [0.1046, 0.1367]
  k      ST=0.8644  [0.8035, 0.9279]
  volume ST=0.2230  [0.1983, 0.2458]
rust
  dose   ST=0.1197  [0.1059, 0.1369]
  k      ST=0.8644  [0.8043, 0.9265]
  volume ST=0.2230  [0.2008, 0.2492]
```

- **The indices are the same**, apart from rounding. JAX uses float32 by
  default. With `jax_enable_x64` on, the largest difference here is 4e-15.
- **The intervals are close, but not equal.** Each engine has its own random
  generator, so `key=0` draws different resamples. With one engine, the same key
  always gives the same interval.

## Data that you already have

The keyword works the same way for the methods that need only inputs and
outputs. Here three methods analyse the last time of 2,000 random runs.

```python
X = jaxgsa.sampling.monte_carlo(problem, 2000, seed=1)
final = concentration(X)[:, -1]

delta = jaxgsa.borgonovo.analyze(problem, X, final, engine="rust", verbose=False)
pawn = jaxgsa.pawn.analyze(problem, X, final, engine="rust", verbose=False)
hdmr = jaxgsa.hdmr.analyze(problem, X, final, engine="rust", verbose=False)

print("input   delta   PAWN   HDMR ST")
for i, name in enumerate(problem.names):
    print(f"{name:6s}  {delta.delta[i]:.3f}   {pawn.pawn[i]:.3f}   {hdmr.ST[i]:.3f}")
```

```
input   delta   PAWN   HDMR ST
dose    0.098   0.098   0.109
k       0.482   0.529   0.860
volume  0.109   0.103   0.209
```

All three put `k` first, as Sobol does. The columns measure different things, so
only the HDMR column can be compared with the Sobol `ST` above.

## When the engine is missing or an option is not supported

jaxgsa never changes the engine by itself. An installation without the compiled
engine raises an `ImportError`. An option that the engine does not support raises
a `ValueError`:

```python
jaxgsa.pawn.analyze(problem, X, final, engine="rust", slice_chunk_size=8)
```

```
ValueError: jaxgsa.pawn: engine='rust' does not support slice_chunk_size; it has no slice batches
```

Leave out `engine`, or pass `engine="jax"`, to run the default engine. The Rust
engine has no derivatives and does not use a GPU. For those, see
[Get derivatives](/guide/differentiation) and
[Run on a GPU or TPU](/guide/gpu).

## See also

- [Compiled engine](/guide/engines): platforms, threads, limits and differences.
- [Benchmarks](/guide/benchmarks): times and memory of both engines.
- [Multi-output and time series](/examples/multi-output): the shape rules.
- [Bootstrap intervals](/examples/bootstrap): what the intervals mean.
