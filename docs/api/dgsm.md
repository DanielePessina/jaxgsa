# DGSM

DGSM ranks inputs by how strongly the output reacts to them on average. The
measure is `nu_i = E[(df/dx_i)^2]`, the mean squared partial derivative over
the input distribution. When the model is JAX-differentiable this is the
cheapest useful method in the package: one autodiff sweep over an ordinary
Monte Carlo sample replaces a whole Saltelli design. The derivative measure
and its link to total-order indices follow
[Sobol' & Kucherenko (2009)](https://doi.org/10.1016/j.matcom.2009.01.023).

Those moments turn into two numbers that frame the total Sobol index:

- `upper_bound_i = C_i * nu_i / Var(Y)`, where `C_i` is the Poincare constant
  of input `i`'s marginal. The Poincare / Sobol-Kucherenko inequality
  ([Sobol' & Kucherenko, 2009](https://doi.org/10.1016/j.matcom.2009.01.023);
  [Lamboni et al., 2013](https://doi.org/10.1016/j.matcom.2013.02.002)) makes
  this a cap when the model is differentiable in `x_i` and `df/dx_i` is
  square-integrable. With jaxgsa's constants it is proved for uniform and
  untruncated Gaussian marginals; for a truncated Gaussian the constant comes
  from a finite-element solve and is not a proven bound. A model with a jump
  (a threshold or a 0/1 flag) does not meet the differentiability condition,
  and the bound can fall below `ST_i`. The reported bound uses sample
  estimates, so it has Monte Carlo error.
- `lower_bound_i = Var(x_i) * mu_i^2 / Var(Y)`, where
  `mu_i = E[df/dx_i]` is the mean signed derivative.
  [Kucherenko & Song (2016)](https://doi.org/10.1007/978-3-319-33507-0_23),
  Theorem 6 (Section 4.1, eq. 31), prove `ST_i >=` this **when input
  `i`'s marginal is an untruncated Gaussian**, and only then. On a uniform or truncated marginal it
  is an estimate: exact when the response is linear in that input, and able to
  sit above the true `ST_i` when it is strongly curved. The
  [DGSM guide page](/guide/methods/dgsm) works through a case where it reads 1.29 for
  an input whose `ST` is 1 by definition.

For the proved marginals, an input whose `upper_bound` is near zero is
provably negligible. That is a stronger statement than a small estimated index,
and it is what DGSM is for.
Confirm anything that rests on `lower_bound` with `jaxgsa.sobol`.

## How to call it

```python
analyze(
    problem: Problem,
    X: Array,
    Y: Array | None = None,
    *,
    fn: Callable | None = None,
    dfdx: Array | None = None,
    standardize_outputs: bool = False,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    batch_size: int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "rust"] = "jax",
) -> DGSMResult
```

There are two calling conventions. Use exactly one.

- Autodiff path: `analyze(problem, X, fn=fn)`. JAX differentiates the model, and
  one pass returns both the Jacobian and the forward outputs.
- Pre-computed path: `analyze(problem, X, Y, dfdx=dfdx)`. Use it when the model
  is not JAX-differentiable, or when the Jacobian comes from somewhere else.

`X` is always required. `fn` together with `Y` or `dfdx`, neither convention,
or only one of `Y` and `dfdx`, raises a `ValueError` that names the argument.
A callable passed as `X` raises a `TypeError`: pass the model as `fn=...`.
Nothing is dropped in silence.

```python
X = jaxgsa.sampling.monte_carlo(problem, 4096, seed=0)

def ishigami_one(x):        # one row (D,) -> scalar ()
    return jnp.sin(x[0]) + 7.0 * jnp.sin(x[1]) ** 2 + 0.1 * x[2] ** 4 * jnp.sin(x[0])

result = jaxgsa.dgsm.analyze(problem, X, fn=ishigami_one, verbose=False)

result.nu           # Array([ 7.8056626, 24.486486 , 10.771026 ], dtype=float32)
result.mu        # Array([-0.06197319, -0.01710795, -0.00092443], dtype=float32)
result.upper_bound  # Array([2.2949116, 7.1991735, 3.1667461], dtype=float32)
result.lower_bound  # Array([9.2871493e-04, 7.0773523e-05, 2.0664183e-07], dtype=float32)
result.variance        # Array(13.6051655, dtype=float32)
```

The upper bounds are all above 1 here, so on Ishigami they exclude nothing.
That is the honest cost of a bound that must hold for every model with these
marginals. `nu` still ranks the inputs, and it agrees with the Sobol answer
that `x2` dominates. Read the near-zero `mu` values as a warning too: every
Ishigami derivative averages to about zero over the symmetric domain, which
makes the lower bound useless and is exactly the non-monotonic case `mu` in
Morris also misses.

## fn takes one sample

`fn` is a one-sample function. It maps one row of shape `(D,)` to a scalar
`()`, a vector `(K,)`, or an array `(T, K)`. This is different from every
other method in this package, which calls the model on the whole `(N, D)`
matrix. `analyze()` does the batching itself, because it has to differentiate
per row.

Wrap a batch model like this:

```python
result = jaxgsa.dgsm.analyze(problem, X, fn=lambda x: model(x[None, :])[0])
```

A batch model passed straight in raises a `ValueError` that names the expected
signature. The check traces `fn` on one row with `jax.eval_shape`, so it never
runs the model and costs an expensive model nothing.

The check adds the "wrap a batch model" advice only when the failure looks like
a batch callable: the function indexes or reduces over a sample axis the row
does not have, or it returns more than two axes. Any other trace failure is
reported plainly. You get the original error and the expected signature, and no
guess at the cause. A model that already takes one row and fails for its own
reason is therefore not sent to write a wrapper it does not need.

## The autodiff mode is chosen by shape

There is no keyword for it. `analyze` compares the number of output slices to
the number of inputs and picks `jax.jacfwd` when `T*K > D`, `jax.jacrev`
otherwise. That is the standard rule: reverse mode costs one pass per output,
forward mode one per input, so you sweep whichever axis is shorter. Both modes
compute the same Jacobian; only the order of float arithmetic differs.

The verbose summary reports which one ran, with the numbers behind the choice:

```
    gradients: reverse-mode autodiff (T*K=1, D=3)
```

```
    gradients: forward-mode autodiff (T*K=10, D=3)
```

## Arguments

DGSM does not support ragged output channels. It requires `dfdx` with one fixed
output layout, so a ragged `Y` raises `NotImplementedError`. Use one
of the methods listed in the [irregular output grids guide](/examples/irregular-outputs)
or analyze each channel with its own derivative array.

`dfdx` mirrors `Y`'s layout with one extra trailing `(D,)` axis: `(N, D)` for a
`(N,)` `Y`, `(N, K, D)` for `(N, K)`, and `(N, T, K, D)` for `(N, T, K)`.

`standardize_outputs=True` reports `nu`, `mu` and `variance` for the
standardized output `(Y - mean) / std`, one mean and one standard deviation per
output slice. DGSM returns dimensional quantities: under `Y -> a*Y + b`,
`mu` scales by `a` and `nu` by `a^2`. Dividing them out puts every slice in
units of its own standard deviation, so slices of different magnitude compare
directly. `upper_bound` and `lower_bound` are ratios and do not move.

`n_bootstrap` resamples rows with replacement. That is exactly the right unit
here: `nu` and `mu` are plain i.i.d. means over rows, and both bounds are
plug-in ratios of those means to `Var(Y)`, recomputed on the same resampled
rows. Intervals come back for all four. `variance` gets none, because it is the
denominator rather than a sensitivity measure, and its uncertainty is already
inside the two bound intervals. The cost is one extra sweep of the Jacobian
over the sample, not one sweep per replicate, because a replicate is a
weighted row sum. `key` is required as soon as `n_bootstrap > 0`.

`batch_size` sets how many sample rows the autodiff path processes at once,
clamped to `N`. The Jacobian accumulates in batches, so this is what bounds
peak memory. `None` derives a width from the memory budget, pricing each row at
a few Jacobian-sized transients (`T*K*D` floats per row times a small live
factor). Set it yourself when a large `T*K*D` blows up device memory.

`engine="rust"` runs the means, the bounds and the bootstrap in compiled CPU
kernels. It is experimental and not on every platform. See
[Compiled engine](/guide/engines). With `Y` and `dfdx`, nothing runs in JAX, and
`batch_size` raises an error, because the engine has no batches. With `fn`, JAX
still differentiates the model, `batch_size` rows at a time, and all derivatives
are then in memory at once: `N * T * K * D` numbers.

`on_invalid` checks the derivative as well as the output, on both calling
conventions. A derivative that blows up poisons `nu` even where the output
itself is finite, so the report names `"Y or its derivative"` for a bad
derivative. On the autodiff path `X` is checked too, and rows are masked before
the batch reduction, so `"drop"` gives the same moments as re-running on the
smaller sample.

DGSM raises on a correlated problem, because the Poincare inequality assumes
independent inputs, and on a categorical one, because a derivative along an
unordered level code has no meaning.

## DGSMResult

| Field | Meaning |
| --- | --- |
| `nu` | `E[(df/dx_i)^2]`, shape `(D,)` / `(K, D)` / `(T, K, D)` |
| `mu` | `E[df/dx_i]`, the mean signed derivative, same shape |
| `upper_bound` | Poincare upper bound on `ST`, proved for uniform and untruncated Gaussian marginals when `df/dx_i` is square-integrable; for a truncated Gaussian the constant is a finite-element value, not a proven bound |
| `lower_bound` | `Var(x_i) * mu_i^2 / Var(Y)`; a lower bound on `ST` for a Gaussian marginal, an estimate otherwise |
| `variance` | output variance per slice, the denominator of both bounds |
| `nu_conf`, `mu_conf`, `upper_bound_conf`, `lower_bound_conf` | `(2, ...)` for `[lower, upper]`, or `None` |
| `ci`, `problem`, `invalid` | the interval record, the problem, the non-finite report |
| `engine` | `"jax"` or `"rust"`: the engine that computed the result |

A zero-variance output slice makes both bounds NaN for that slice and raises a
`JaxgsaWarning` naming it. Under `on_invalid="skip"` the bounds are still NaN,
but there is no warning.

## Poincare constants

```python
poincare_constant(spec: InputSpec) -> float
axis_constants(problem: Problem) -> tuple[np.ndarray, np.ndarray]
```

`poincare_constant` returns `C(p)` for one marginal: `(high - low)^2 / pi^2`
for a uniform, `variance` for an unbounded Gaussian, and a numerical spectral
solve for a truncated one, using the spectral approach described by
[Roustant, Barthe & Iooss (2017)](https://doi.org/10.1214/17-EJS1310).
An open side of a truncated Gaussian is stood in for
at 8 sigma, which carries the whole mass to float precision. A categorical
marginal raises, since the inequality needs a continuous density.

`axis_constants` returns `(C, Var)` for the whole problem, each `(D,)`: the
Poincare constants and the marginal variances, the two factors in the upper and
lower bounds.

```python
jaxgsa.dgsm.axis_constants(problem)
# (array([4., 4., 4.]), array([3.28986813, 3.28986813, 3.28986813]))
```

For a uniform on `[-pi, pi]` that is `(2pi)^2 / pi^2 = 4` and
`(2pi)^2 / 12 = 3.2899`.

## indices

```python
indices(problem, X, Y=None, *, fn=None, dfdx=None,
        standardize_outputs=False, batch_size=None) -> DGSMIndices
```

The four measures as plain arrays, with no checks and no result object, so it
composes with `jax.jit`, `jax.vmap`, `jax.grad` and `jax.jacrev`. That last one
matters here: it is what lets you differentiate a bound with respect to
something upstream.

## References

- **Derivative measure and uniform/Gaussian upper bounds:** Sobol', I. M., &
  Kucherenko, S. (2009).
  [Derivative based global sensitivity measures and their link with global sensitivity indices](https://doi.org/10.1016/j.matcom.2009.01.023).
  *Mathematics and Computers in Simulation*, 79(10), 3009–3017.
- **General Poincare upper-bound link:** Lamboni, M., Iooss, B., Popelin, A.-L., &
  Gamboa, F. (2013).
  [Derivative-based global sensitivity measures: General links with Sobol' indices and numerical tests](https://doi.org/10.1016/j.matcom.2013.02.002).
  *Mathematics and Computers in Simulation*, 87, 45–54.
- **Gaussian lower bound and its assumptions:** Kucherenko, S., & Song, S. (2016).
  [Derivative-Based Global Sensitivity Measures and Their Link with Sobol' Sensitivity Indices](https://doi.org/10.1007/978-3-319-33507-0_23).
  In *Monte Carlo and Quasi-Monte Carlo Methods*, Springer Proceedings in
  Mathematics & Statistics, 163, 455–469.
  [Open author manuscript](https://arxiv.org/abs/1605.07830).
- **Poincare constants for truncated distributions:** Roustant, O., Barthe, F., &
  Iooss, B. (2017).
  [Poincaré inequalities on intervals – application to sensitivity analysis](https://doi.org/10.1214/17-EJS1310).
  *Electronic Journal of Statistics*, 11(2), 3081–3119.

Related docs:

- [DGSM guide page](/guide/methods/dgsm)
- [Methods](/guide/methods)
- [API reference](/api/)
