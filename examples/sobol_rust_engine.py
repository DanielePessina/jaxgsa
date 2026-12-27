"""One study on two engines. Only the ``engine`` keyword changes.

``engine="rust"`` comes with the jaxgsa wheels for macOS (Apple silicon), Linux and Windows only.
The docs page ``docs/examples/rust-engine.md`` explains the output.
"""

import time

import numpy as np

import jaxgsa

times = np.linspace(0.0, 5.0, 50)
problem = jaxgsa.Problem.from_dict({"dose": (50.0, 150.0), "k": (0.1, 1.0), "volume": (5.0, 20.0)})


def concentration(X: np.ndarray) -> np.ndarray:
    """An ordinary NumPy model: drug concentration at 50 times, shape ``(n, 50)``."""
    dose, k, volume = np.asarray(X).T[:, :, None]
    return dose / volume * np.exp(-k * times)


# One Sobol analysis with intervals, on each engine.
design = jaxgsa.sobol.sample(problem, base_n=4096, seed=0, verbose=False)
Y = concentration(design.samples)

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

# The two engines give the same indices, and slightly different intervals.
for name in ("S1", "ST"):
    jax_values, rust_values = (np.asarray(getattr(r, name)) for r in results.values())
    print(f"largest difference in {name}: {np.abs(jax_values - rust_values).max():.0e}")

for engine, result in results.items():
    lower, upper = np.asarray(result.ST_conf)[:, -1]  # the last time
    print(engine)
    for i, name in enumerate(problem.names):
        print(f"  {name:6s} ST={result.ST[-1, i]:.4f}  [{lower[i]:.4f}, {upper[i]:.4f}]")

# Three methods on data that already exist.
X = jaxgsa.sampling.monte_carlo(problem, 2000, seed=1)
final = concentration(X)[:, -1]

delta = jaxgsa.borgonovo.analyze(problem, X, final, engine="rust", verbose=False)
pawn = jaxgsa.pawn.analyze(problem, X, final, engine="rust", verbose=False)
hdmr = jaxgsa.hdmr.analyze(problem, X, final, engine="rust", verbose=False)

print("input   delta   PAWN   HDMR ST")
for i, name in enumerate(problem.names):
    print(f"{name:6s}  {delta.delta[i]:.3f}   {pawn.pawn[i]:.3f}   {hdmr.ST[i]:.3f}")
