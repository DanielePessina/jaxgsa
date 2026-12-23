"""The Sobol estimator formulas, one function per named estimator.

A Saltelli design gives four output vectors per base point: ``A``, ``B``,
``AB_j`` (``A`` with column j taken from ``B``) and, when the design was
drawn with ``calc_second_order=True``, ``BA_j``. Several different
estimators turn those vectors into a first-order index ``S1`` and a
total-order index ``ST``. They all converge to the same numbers, and they
differ in how much sampling noise they carry, and in whether they can
return a value outside ``[0, 1]``.

``jaxgsa.sobol.analyze`` and ``jaxgsa.sobol.indices`` choose one with
``estimator=``. This module holds every formula, and nothing else: no
shape handling, no diagnostics, no policy.

The named schemes
-----------------

Each name picks a first-order formula and a total-order formula together.

=================== ============================ =========================
Name                First order                  Total order
=================== ============================ =========================
``saltelli-jansen`` Sobol'-Mauntz, Saltelli 2010 Jansen 1999
``jansen``          Jansen 1999                  Jansen 1999
``janon-monod``     Janon 2014 / Monod 2006      Janon 2014 / Monod 2006
``martinez``        Martinez 2011                Martinez 2011
``mauntz-kucherenko`` Sobol' 2007                Sobol' 2007
``azzini-rosati``   Azzini, Mara, Rosati 2021    Azzini, Mara, Rosati 2021
=================== ============================ =========================

``saltelli-jansen`` is the default: Jansen's total-order estimator is a
mean of squares, so it can never go negative, and it is also SALib's
default, which keeps cross-library comparisons plain. Users screen on
``ST``, and a negative ``ST`` invites the clipping that jaxgsa refuses to
do.

A note on the first-order label. The default's first-order formula is
``E[B (AB_j - A)] / Var(Y)``. That is not the Saltelli (2002) estimator,
which is the plain cross-moment ``E[B AB_j] - f0^2``. It is the improved
form of Sobol', Tarantola, Gatelli, Kucherenko and Mauntz (2007), which
Saltelli et al. (2010) tabulate and recommend. So ``mauntz-kucherenko``
and ``saltelli-jansen`` share their first-order formula on purpose, and
differ only in the total order.

Variance normaliser
-------------------

``saltelli-jansen``, ``jansen`` and ``mauntz-kucherenko`` divide by a
pooled output variance over ``concat(A, B)``, that is ``2N`` points.
``janon-monod`` and ``martinez`` build their own denominator from the
same pair of vectors they use in the numerator, which is the point of
those estimators. ``azzini-rosati`` shares one denominator between its
first-order and total-order formulas, which is what makes it hold
``S1 <= ST`` for every sample on which ``ST`` is not NaN.

Sample cost
-----------

Every scheme except ``azzini-rosati`` reads only ``A``, ``B`` and ``AB``,
so it runs on the ``N(D+2)`` design. ``azzini-rosati`` also reads ``BA``,
so it needs the ``N(2D+2)`` design, that is ``calc_second_order=True``.

Negative estimates
------------------

Every first-order estimator here can return a negative index. That is not
a defect, and it is not a sign that the sample is too small.

The mechanism is the same for all of them. The index is formed as a
difference of two correlated Monte Carlo estimates: a cross-moment minus
a squared mean, or one minus a mean square. The difference is unbiased
but noisy, so when the true index is near zero the sampling error is
larger than the index, and roughly half the estimates land below zero.
Owen (2013) states it directly: the cross-moment form "has very large
variance when tau^2_u << mu^2", whereas a squared-difference form "is a
sum of squares, hence nonnegative. If the true tau^2_u = 0, then the
estimate is 0 with probability one".

Note what that last sentence does *not* say about first order. A Jansen
first-order estimate is *one minus* a sum of squares, so it is bounded
above by 1 and unbounded below (measured -0.59 on Sobol-G at
``base_n = 32``); only the total order is a bare sum of squares and
therefore non-negative. So for Jansen, and for the default pairing that
borrows Jansen's total order, ``ST`` cannot go negative but ``S1`` can.
The other schemes do not even have that: see the list below.

jaxgsa's measurements agree, on Sobol-G with 40 seeds at
``base_n`` = 64 / 256 / 1024 / 4096: the default ``saltelli-jansen``
pairing returns a negative first-order value for one parameter or
another in 100 / 88 / 65 / 30 per cent of runs, ``jansen`` in
50 / 57 / 30 / 45 per cent, and ``azzini-rosati`` in 0 per cent, every
time. The rate falls with N for the default pairing; it does not fall
monotonically for ``jansen``. Negative values are expected, not a bug.

What is non-negative, exactly and on every sample:

* the total order of ``saltelli-jansen`` and ``jansen``, both Jansen's
  mean of squares. In floating point it is non-negative or NaN, in every
  order in which XLA can compile it (Lean:
  ``JaxgsaLean.Float.zero_le_jansenTotal_of_productTree``). NaN comes from a
  NaN input, a pooled variance that is zero in exact arithmetic (every A
  and B output is the same value) or not above zero after rounding, or
  overflow.
* nothing in ``janon-monod``, ``martinez`` or ``mauntz-kucherenko``.

``azzini-rosati`` is the only scheme that holds ``S1_j <= ST_j`` on every
sample on which ``ST_j`` is not NaN. The others cross that bound often at
a small N: on Sobol-G with 64 base points, roughly 40 per cent of their
per-parameter estimates do.

Investigate a negative value only if it is large, if it appears for a
parameter whose index is demonstrably not near zero, or if it grows with
N. Do not clip a negative value before ranking parameters. Clipping is a
display choice and nothing more: it biases upward in exactly the
near-zero regime where the ranking decision is being made.

References
----------

- Jansen, M.J.W. (1999). Analysis of variance designs for model output.
  *Computer Physics Communications* 117(1-2):35-43.
- Sobol', I.M., Tarantola, S., Gatelli, D., Kucherenko, S., Mauntz, W.
  (2007). Estimating the approximation error when fixing unessential
  factors in global sensitivity analysis. *Reliability Engineering and
  System Safety* 92(7):957-960.
- Saltelli, A. et al. (2010). Variance based sensitivity analysis of
  model output. *Computer Physics Communications* 181(2):259-270.
- Monod, H., Naud, C., Makowski, D. (2006). Uncertainty and sensitivity
  analysis for crop models. In *Working with Dynamic Crop Models*.
- Janon, A., Klein, T., Lagnoux, A., Nodet, M., Prieur, C. (2014).
  Asymptotic normality and efficiency of two Sobol index estimators.
  *ESAIM: Probability and Statistics* 18:342-364.
- Martinez, J.-M. (2011). Analyse de sensibilite globale par
  decomposition de la variance. GdR MASCOT-NUM presentation.
- Azzini, I., Mara, T.A., Rosati, R. (2021). Comparison of two sets of
  Monte Carlo estimators of Sobol' indices. *Environmental Modelling and
  Software* 144:105167.
- Owen, A.B. (2013). Better estimation of small Sobol' sensitivity
  indices. *ACM TOMACS* 23(2):11.
"""

from collections.abc import Callable
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

Estimator = Literal[
    "saltelli-jansen",
    "jansen",
    "janon-monod",
    "martinez",
    "mauntz-kucherenko",
    "azzini-rosati",
]
"""The name of a first-order plus total-order estimator pair."""

ESTIMATORS: tuple[str, ...] = (
    "saltelli-jansen",
    "jansen",
    "janon-monod",
    "martinez",
    "mauntz-kucherenko",
    "azzini-rosati",
)
"""Every accepted ``estimator=`` value, in the order the error message lists them."""

DEFAULT_ESTIMATOR: Estimator = "saltelli-jansen"
"""The estimator used when the caller does not ask for one."""

NEEDS_BA: frozenset[str] = frozenset({"azzini-rosati"})
"""Estimators that read the BA blocks, so they need ``calc_second_order=True``."""


def requires_second_order_design(estimator: str) -> bool:
    """Report whether an estimator needs the BA blocks of the Saltelli design.

    Args:
        estimator: One of :data:`ESTIMATORS`.

    Returns:
        True when the estimator can only run on a design drawn with
        ``calc_second_order=True``.
    """
    return estimator in NEEDS_BA


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


#
# An index is NaN exactly where its denominator is zero in exact arithmetic
# (Lean: ``JaxgsaLean.isDefined``, ``firstDen`` and ``totalDen``). A rounded
# variance cannot answer that question. It is centred on a rounded mean, so
# for outputs that are all one value it comes out tiny and positive, not 0.
# Its reciprocal is then huge, and so is the index, with no warning: Jansen's
# ``ST`` was 8.2e32 in float64 and 1.1e16 in float32 on 16 base points of a
# 0/1 output whose A and B values were all 0. So each denominator here has an
# exact test, made with equality comparisons:
#
# * a variance is zero exactly when every value it is computed from is the
#   same value (:func:`_is_constant`, :func:`_pooled_is_constant`);
# * the Azzini-Rosati denominator, a sum of squared differences, is zero
#   exactly when every difference is zero.
#
# ``-0`` and ``+0`` compare equal, as they are equal in exact arithmetic. A
# NaN is not equal to itself, so a NaN output fails the test, and its NaN
# variance gives a NaN index anyway.
#
# A second rule applies on top: a denominator is used only where it is also
# above zero after rounding (:func:`_positive_ratio`). Outputs that differ,
# but by so little that their squared differences underflow to 0, therefore
# give NaN although the exact denominator is not 0. jaxgsa does not try to
# recover those.
#
# The tests compare the standardized outputs. Standardization maps equal
# outputs to equal values, and the comparisons stay exact on the fused
# routes too (measured). A squared difference does not: inside one fused
# executable, ``(A - AB_j)^2`` of two equal outputs can come out a little
# above 0 (see :func:`_jansen`). That is why the tests compare values
# instead of reading a rounded difference or variance.


def _is_constant(x: Array) -> Array:
    """Report, per column, whether every value of ``x`` is the same value.

    This is the exact test for a zero variance.

    Args:
        x: Shape ``(N,)`` or ``(N, D)``.

    Returns:
        Boolean, shape ``()`` or ``(D,)``.
    """
    return jnp.all(x == x[0], axis=0)


def _pooled_is_constant(u: Array, v: Array) -> Array:
    """Report, per column, whether every value of ``u`` and ``v`` is one value.

    This is the exact test for a zero pooled variance of ``concat(u, v)``.

    Args:
        u: Shape ``(N,)``, ``(N, 1)`` or ``(N, D)``.
        v: Broadcastable against ``u``.

    Returns:
        Boolean, shape ``()`` or ``(D,)``.
    """
    return jnp.all(u == u[0], axis=0) & jnp.all(v == u[0], axis=0)


def _positive_ratio(numerator: Array, denominator: Array, zero: Array | None = None) -> Array:
    """Divide where the denominator is not exactly zero and is above zero.

    The result is NaN where ``zero`` is true, and where the rounded
    denominator is zero, negative or NaN.

    Args:
        numerator: Any shape.
        denominator: Broadcastable to ``numerator``.
        zero: True where the denominator is zero in exact arithmetic, from an
            equality test. ``None`` when the caller has no such test.

    Returns:
        The elementwise ratio, NaN where it is not defined.
    """
    ok = denominator > 0
    if zero is not None:
        ok = ok & ~zero
    return jnp.where(ok, numerator / jnp.where(ok, denominator, 1.0), jnp.nan)


def _pooled_inv_var(A: Array, B: Array) -> tuple[Array, Array]:
    """Return ``1 / Var(concat(A, B))`` and whether that variance is not usable.

    Centering before squaring avoids the catastrophic cancellation that
    afflicts the naive ``E[x^2] - E[x]^2`` form for large-magnitude outputs.
    The divisor is ``2N``, matching ``jnp.var``'s ``ddof=0`` convention.

    It is not usable where every value of ``A`` and ``B`` is the same value,
    so the exact pooled variance is 0. An equality test finds these outputs.
    The computed variance does not: it is centred on a rounded mean, so it
    comes out tiny and positive. On 16 base points of a 0/1 output whose A
    and B values are all 0, it gave a Jansen ``ST`` of 8.2e32 in float64
    before this test. It is also not usable where the computed variance is
    not above zero, for outputs that differ by less than its rounding.
    Elsewhere it is ``1 / var`` of a positive ``var``, so it is never
    negative.

    Args:
        A: Model outputs from the A base matrix, shape ``(N,)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        ``(inv_var, undefined)``, two scalars. ``inv_var`` is 1 where
        ``undefined`` is true, and the caller must set its result to NaN
        there. A NaN factor instead would make the reverse-mode gradient of
        the whole slice NaN, also for a loss that does not read the slice.
    """
    N = A.shape[0]
    pooled_mean = (jnp.mean(A) + jnp.mean(B)) / 2.0
    A_c = A - pooled_mean
    B_c = B - pooled_mean
    var = (jnp.sum(A_c**2) + jnp.sum(B_c**2)) / (2 * N)
    inv_var = _positive_ratio(jnp.ones_like(var), var, _pooled_is_constant(A, B))
    undefined = jnp.isnan(inv_var)
    return jnp.where(undefined, 1.0, inv_var), undefined


def _column_cross_moment(u: Array, v: Array) -> Array:
    """Return ``mean(u * v, axis=0)`` for a single-column ``u`` paired with ``v``.

    The pairings this module computes (Janon-Monod, Martinez, Mauntz-
    Kucherenko) multiply a single column against every column of a matrix.
    Written literally as ``u[:, None] * v`` that is a broadcast ``(N, 1)``
    by ``(N, D)`` multiply followed by a reduction over the sample axis, and
    the CPU backend compiles that pattern several times slower than the
    equivalent matrix-vector product ``u @ v`` (measured 2-5x at N=16384,
    D=30, float32; the two are the same sum ``(1/N) sum_n u[n] v[n, j]``).
    ``v`` must have shape ``(N, D)`` with ``D >= 1`` and ``u`` shape
    ``(N,)`` or ``(N, 1)``.

    Args:
        u: The single column, shape ``(N,)`` or ``(N, 1)``.
        v: The matrix to pair it with, shape ``(N, D)``.

    Returns:
        The per-column cross-moment, shape ``(D,)``.
    """
    return (jnp.ravel(u) @ v) / v.shape[0]


def _paired_ratio(u: Array, v: Array) -> Array:
    """Janon-Monod ratio for a pair of output vectors that share some inputs.

    Both the numerator and the denominator use the same pooled mean
    ``E[(u + v) / 2]`` and the same pooled second moment, taken over the two
    vectors together. That is the whole idea of the estimator: a shared,
    self-consistent normaliser has an asymptotic variance no larger than the
    classical one, with equality only at an index of exactly 0 or 1.

    The denominator is the pooled variance of ``u`` and ``v_j``, a
    raw-moment difference. It is NaN where every value of ``u`` and ``v_j``
    is the same value, which an equality test finds, and where the rounded
    difference is not above zero. Before the equality test, a ``u`` and
    ``v_j`` that were both all one value gave a ratio of 1 (both sides were
    the same rounding noise), so ``S1 = 1`` and ``ST = 0``.

    Args:
        u: One member of the pair, shape ``(N, 1)`` or ``(N, D)``.
        v: The other member, broadcastable against ``u``, shape ``(N, D)``.

    Returns:
        The estimated variance fraction explained by the inputs the pair
        holds in common, shape ``(D,)``.
    """
    mean_uv = jnp.mean((u + v) / 2.0, axis=0)
    if u.shape[1] == 1:
        # matvec form of mean(u * v); see _column_cross_moment.
        numerator = _column_cross_moment(u, v) - mean_uv**2
    else:
        numerator = jnp.mean(u * v, axis=0) - mean_uv**2
    denominator = jnp.mean((u**2 + v**2) / 2.0, axis=0) - mean_uv**2
    return _positive_ratio(numerator, denominator, _pooled_is_constant(u, v))


def _correlation(u: Array, v: Array) -> Array:
    """Column-wise Pearson correlation between ``u`` and each column of ``v``.

    Args:
        u: One member of the pair, shape ``(N, 1)`` or ``(N, D)``.
        v: The other member, shape ``(N, D)``.

    Returns:
        Correlation per column, shape ``(D,)``. NaN where either vector is
        all one value, which an equality test finds, and where the rounded
        spread is not above zero. The centred variances cannot show a
        constant vector: they are centred on rounded means, so they come out
        tiny and positive. Before the equality test, a constant ``u`` gave a
        correlation of rounding noise (about -2.5e-17 in float64), so
        Martinez reported ``ST = 1``.
    """
    u_c = u - jnp.mean(u, axis=0)
    v_c = v - jnp.mean(v, axis=0)
    if u.shape[1] == 1:
        # matvec form of mean(u_c * v_c); see _column_cross_moment.
        covariance = _column_cross_moment(u_c, v_c)
    else:
        covariance = jnp.mean(u_c * v_c, axis=0)
    product = jnp.mean(u_c**2, axis=0) * jnp.mean(v_c**2, axis=0)
    # The slope of a square root at 0 is infinite, and a reverse-mode gradient
    # multiplies it by 0. One such column would make the whole gradient NaN.
    zero = _is_constant(u) | _is_constant(v) | ~(product > 0)
    spread = jnp.sqrt(jnp.where(zero, 1.0, product))
    return _positive_ratio(covariance, spread, zero)


# ---------------------------------------------------------------------------
# First-order plus total-order formulas. Signature: (A, AB, B) -> (S1, ST)
# ---------------------------------------------------------------------------


def _jansen(A: Array, AB: Array, B: Array) -> tuple[Array, Array]:
    """Jansen (1999) for both orders.

    Both numerators are mean squared differences. That makes the total
    order non-negative, and its numerator is unbiased for ``V_Tj``:
    ``E[(A - AB_j)^2] / 2 = V_Tj``. An inert input reads ``ST = 0``
    exactly, not merely on average, because the model then returns the same
    value for ``A`` and for ``AB_j``, so every squared difference is zero.
    In floating point this holds if and only if ``1 / Var(Y)`` is finite
    (Lean: ``JaxgsaLean.Float.jansenTotal_eq_zero_iff_of_inert``, and
    ``jansenTotalScaledInvVar_eq_zero_iff_of_flush`` for the order XLA
    compiles, with subnormals flushed), on the
    routes where this function receives the standardized outputs as finished
    arrays: the default ``analyze``, ``analyze(on_invalid="skip")`` with a
    multi-output ``Y``, ``indices`` and ``vmap(indices)`` without ``jit``,
    and the bootstrap point estimate and draws. Where every value of ``A``
    and ``B`` is the same, the index is NaN instead.

    On the fused routes, ``jit(indices)`` with any ``Y`` and
    ``analyze(on_invalid="skip")`` with a scalar ``Y``, XLA compiles the
    standardization and this function into one executable and rewrites its
    arithmetic, so the squared difference of two equal outputs can keep a
    rounding residue. The inert ``ST`` there is a small positive number, not
    0: measured 1.2e-33 to 8.5e-31 in float64 and 2.8e-16 to 5.6e-15 in
    float32 (a smooth 4-input model with one inert input, base_n=256, 24 runs
    per route and dtype). The values themselves still compare equal there,
    which is why the NaN tests in this module compare values.
    (The reported index divides that numerator by an estimated variance, so
    the ratio itself is not exactly unbiased.) First order is
    *one minus* such a term, so it is bounded above by 1 and can still
    come out negative::

        S1_j = 1 - E[(B - AB_j)^2] / (2 Var(Y))
        ST_j =     E[(A - AB_j)^2] / (2 Var(Y))

    ``B`` and ``AB_j`` share only column j, so their squared difference
    estimates the variance that everything *except* j explains. ``A`` and
    ``AB_j`` share everything except column j, so theirs estimates the
    variance j is responsible for, interactions included.

    Args:
        A: Model outputs from the A base matrix, shape ``(N,)``.
        AB: Model outputs from each cross-matrix AB_j, shape ``(N, D)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        ``(S1, ST)``, each of shape ``(D,)``.
    """
    inv_var, undefined = _pooled_inv_var(A, B)
    S1 = 1.0 - 0.5 * jnp.mean((B[:, None] - AB) ** 2, axis=0) * inv_var
    ST = 0.5 * jnp.mean((A[:, None] - AB) ** 2, axis=0) * inv_var
    return jnp.where(undefined, jnp.nan, S1), jnp.where(undefined, jnp.nan, ST)


def _janon_monod(A: Array, AB: Array, B: Array) -> tuple[Array, Array]:
    """Janon et al. (2014), the estimator introduced by Monod et al. (2006).

    Args:
        A: Model outputs from the A base matrix, shape ``(N,)``.
        AB: Model outputs from each cross-matrix AB_j, shape ``(N, D)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        ``(S1, ST)``, each of shape ``(D,)``.
    """
    # (B, AB_j) share column j alone, so their shared variance is S1_j.
    S1 = _paired_ratio(B[:, None], AB)
    # (A, AB_j) share every column but j, so their shared variance is the
    # part j is not responsible for; one minus it is the total order.
    ST = 1.0 - _paired_ratio(A[:, None], AB)
    return S1, ST


def _martinez(A: Array, AB: Array, B: Array) -> tuple[Array, Array]:
    """Martinez (2011): the same pairings as Janon-Monod, read as correlations.

    Using the empirical correlation coefficient is what lets Martinez's
    intervals come from a Fisher transform rather than a bootstrap. jaxgsa
    does not use that interval; the point estimate is the same quantity
    either way.

    Args:
        A: Model outputs from the A base matrix, shape ``(N,)``.
        AB: Model outputs from each cross-matrix AB_j, shape ``(N, D)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        ``(S1, ST)``, each of shape ``(D,)``.
    """
    S1 = _correlation(B[:, None], AB)
    ST = 1.0 - _correlation(A[:, None], AB)
    return S1, ST


def _mauntz_kucherenko(A: Array, AB: Array, B: Array) -> tuple[Array, Array]:
    """Sobol' et al. (2007), the improved formulas for both orders::

        S1_j = E[B (AB_j - A)] / Var(Y)
        ST_j = E[A (A - AB_j)] / Var(Y)

    The first-order formula is the one the default scheme also uses. The
    total-order formula differs from Jansen: it is not a sum of squares, so
    it can return a small negative value. It also carries the uncentred
    second moment ``E[A^2]``, which would make it noisier next to a large
    output mean; in practice this is moot, because every caller standardizes
    ``A`` and ``B`` to mean 0 before either estimator formula runs (see
    :func:`jaxgsa.sobol._analyze._separate_output_values`).

    The two cross-moments are written as matrix-vector products instead of
    broadcast products followed by a sample-axis reduction: ``E[B AB_j]`` is
    ``B @ AB / N`` and ``E[B A]`` is ``B @ A / N``, so ``S1_j`` is
    ``(B @ AB - B @ A) / (N Var(Y))``, and ``ST_j`` likewise
    ``(A @ A - A @ AB) / (N Var(Y))``. The broadcast form compiles several
    times slower on the CPU backend (see :func:`_column_cross_moment`), and
    the matvec form rounds differently only in the last bits. For an inert
    parameter, ``AB_j`` is bit-for-bit ``A``, so both estimates are 0 in
    exact arithmetic. In floating point they are 0 only up to rounding:
    ``B @ AB`` (a matrix-vector product) and ``B @ A`` (a dot product) sum
    in different orders, so their difference is a few ulps, not 0.

    Args:
        A: Model outputs from the A base matrix, shape ``(N,)``.
        AB: Model outputs from each cross-matrix AB_j, shape ``(N, D)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        ``(S1, ST)``, each of shape ``(D,)``.
    """
    inv_var, undefined = _pooled_inv_var(A, B)
    N = A.shape[0]
    S1 = ((B @ AB - B @ A) / N) * inv_var
    ST = ((A @ A - A @ AB) / N) * inv_var
    return jnp.where(undefined, jnp.nan, S1), jnp.where(undefined, jnp.nan, ST)


def _azzini_rosati(A: Array, AB: Array, BA: Array, B: Array) -> tuple[Array, Array]:
    """Azzini, Mara and Rosati (2021), which reads all four blocks.

    Write ``u_j = AB_j - A`` and ``v_j = B - BA_j``. Both are the effect of
    moving column j from its A value to its B value, once with the other
    columns held at A and once with them held at B. Then::

        S1_j = 2 * sum(u_j v_j)         / sum((A - B)^2 + (BA_j - AB_j)^2)
        ST_j = sum(u_j^2 + v_j^2)       / sum((A - B)^2 + (BA_j - AB_j)^2)

    One denominator serves both, and ``u^2 + v^2 = 2uv + (u - v)^2``. The
    code computes ``ST_j`` as ``S1_j + sum((u_j - v_j)^2) / den``: the same
    number in exact arithmetic, and a non-negative term added to ``S1_j`` in
    floating point. Rounding never makes ``a + b`` smaller than ``a`` when
    ``b >= 0``, so ``S1_j <= ST_j`` holds on every sample in float32 and
    float64 too, which neither Saltelli nor Jansen does. The one exception is
    an ``ST_j`` of NaN: a denominator that is zero in exact arithmetic or
    after rounding, a NaN input, or quotients that
    overflow (``S1_j = -inf`` from a tiny denominator, or both sums
    ``+inf``, which gives a finite ``S1_j`` and ``ST_j = 0 + inf / inf``).
    Lean proves this, for any summation order and with or without flush to
    zero: ``JaxgsaLean.Float.azziniFirst_le_azziniTotal_of_squares`` and
    ``JaxgsaLean.Float.azziniFirst_le_azziniTotal_of_flush``. (Summing
    ``u^2 + v^2`` directly rounds ``2 sum(uv)`` and ``sum(u^2 + v^2)``
    separately and breaks the bound by an ulp on some samples.) First order can still go negative,
    when the cross term is negative. The shared denominator also makes both
    formulas robust to a large output mean, because every term in it is a
    difference, so the mean cancels before anything is squared.

    The denominator is zero in exact arithmetic exactly when ``A == B`` and
    ``BA_j == AB_j`` on every base point. An equality test finds that. It
    does not depend on the rounded sum, which on the fused routes
    (``jit(indices)``, ``analyze(on_invalid="skip")`` with a scalar ``Y``)
    could keep a rounding residue, as Jansen's squared differences do there
    (see :func:`_jansen`). A nonzero difference whose square underflows to 0
    also gives NaN, although the exact denominator is not 0.

    Args:
        A: Model outputs from the A base matrix, shape ``(N,)``.
        AB: Model outputs from each cross-matrix AB_j, shape ``(N, D)``.
        BA: Model outputs from each cross-matrix BA_j, shape ``(N, D)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        ``(S1, ST)``, each of shape ``(D,)``.
    """
    u = AB - A[:, None]
    v = B[:, None] - BA
    # E[(A - B)^2] = 2 Var(Y), and AB_j and BA_j share no column at all, so
    # E[(BA_j - AB_j)^2] = 2 Var(Y) too. The sum therefore estimates 4 Var(Y).
    denominator = jnp.sum((A - B)[:, None] ** 2 + (BA - AB) ** 2, axis=0)
    zero = jnp.all(A == B) & jnp.all(BA == AB, axis=0)
    S1 = _positive_ratio(2.0 * jnp.sum(u * v, axis=0), denominator, zero)
    ST = S1 + _positive_ratio(jnp.sum((u - v) ** 2, axis=0), denominator, zero)
    return S1, ST


def _saltelli_jansen(A: Array, AB: Array, B: Array) -> tuple[Array, Array]:
    """The default pairing: Sobol'-Mauntz first order, Jansen total order.

    Built from the two formulas this module already has, rather than a
    separately maintained fused kernel: ``_mauntz_kucherenko``'s ``S1`` and
    ``_jansen``'s ``ST`` are exactly the formulas ``saltelli-jansen`` uses.
    An earlier version of this module hand-fused the two into one function
    that computed the pooled variance once and shared it, and kept a comment
    claiming that fusion was needed for the default scheme to produce
    bit-for-bit its historical numbers. It was verified bitwise identical to
    this construction, in float32 and float64, under ``jit``
    (``scratchpad/fix/sobol/repro_fused_vs_generic.py``), so the fusion
    bought nothing but a second place to keep the same two formulas in sync.

    Args:
        A: Model outputs from the A base matrix, shape ``(N,)``.
        AB: Model outputs from each cross-matrix AB_j, shape ``(N, D)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        ``(S1, ST)``, each of shape ``(D,)``.
    """
    S1, _ = _mauntz_kucherenko(A, AB, B)
    _, ST = _jansen(A, AB, B)
    return S1, ST


_FIRST_TOTAL: dict[str, Callable[[Array, Array, Array], tuple[Array, Array]]] = {
    "saltelli-jansen": _saltelli_jansen,
    "jansen": _jansen,
    "janon-monod": _janon_monod,
    "martinez": _martinez,
    "mauntz-kucherenko": _mauntz_kucherenko,
}


# ---------------------------------------------------------------------------
# Kernel builders
# ---------------------------------------------------------------------------


def first_total_kernel(
    estimator: str,
) -> Callable[[Array, Array, Array], tuple[Array, Array]]:
    """Return the ``(A, AB, B) -> (S1, ST)`` function for a named estimator.

    Args:
        estimator: One of :data:`ESTIMATORS`, excluding those in
            :data:`NEEDS_BA`.

    Returns:
        A pure JAX function of the three output vectors.

    Raises:
        KeyError: If the name needs the BA blocks, or is not an estimator.
            Both entry points validate the name and the design before
            reaching here, so either is a programming error.
    """
    # requires_second_order_design (backed by NEEDS_BA) is the one place that
    # says which estimators need the BA blocks; this used to ask the same
    # question a second way, by dict membership, which could drift from it.
    if requires_second_order_design(estimator):
        raise KeyError(
            f"{estimator!r} has no first-order-only kernel; use second_order_kernel for it"
        )
    return _FIRST_TOTAL[estimator]


def second_order_kernel(
    estimator: str,
) -> Callable[[Array, Array, Array, Array], tuple[Array, Array, Array]]:
    """Return the ``(A, AB, BA, B) -> (S1, ST, S2)`` function for an estimator.

    The second-order formula is Saltelli (2002) for every scheme::

        V_jk  = E[BA_j AB_k - A B] / Var(Y)
        S2_jk = V_jk - S1_j - S1_k

    Only the ``S1_j`` and ``S1_k`` it subtracts come from the chosen scheme.
    No published pairwise estimator exists for most of these schemes, and
    inventing one would be worse than reusing the one that is published.

    Args:
        estimator: One of :data:`ESTIMATORS`.

    Returns:
        A pure JAX function of the four output vectors.
    """

    def kernel(A: Array, AB: Array, BA: Array, B: Array) -> tuple[Array, Array, Array]:
        if estimator == "azzini-rosati":
            S1, ST = _azzini_rosati(A, AB, BA, B)
        else:
            S1, ST = _FIRST_TOTAL[estimator](A, AB, B)
        inv_var, undefined = _pooled_inv_var(A, B)
        # Vjk = E[BA_j AB_k] - E[A B], over the sample axis. The cross-moment
        # E[BA_j AB_k] is written as an explicit matrix product, ``BA.T @ AB``,
        # instead of a materialised ``(N, D, D)`` outer product followed by a
        # reduction. The two are the same quantity -- ``(1/N) sum_n BA[n,j]
        # AB[n,k]`` -- but the GEMM accumulates inside the matmul kernel, so no
        # ``(N, D, D)`` intermediate ever exists, which is faster and much
        # cheaper in memory as N and D grow. Measured against the outer form in
        # ``tmp/bench_s2_matmul.py``: up to 20x faster and lower peak memory on
        # the workloads this library targets, with float32/float64 agreement to
        # rounding noise (max |outer - matmul| ~3e-16 in float64, float32
        # errors vs a float64 reference both ~2e-7) and identical reverse- and
        # forward-mode gradients to ~7e-18.
        N = A.shape[0]
        Vjk = (BA.T @ AB / N - jnp.mean(A * B)) * inv_var
        S2 = jnp.where(undefined, jnp.nan, Vjk) - S1[:, None] - S1[None, :]
        return S1, ST, S2

    return kernel


# ---------------------------------------------------------------------------
# Weighted-moment forms, for the bootstrap
# ---------------------------------------------------------------------------
#
# A bootstrap resample is a vector of counts ``c`` (how often each base row was
# drawn). Every estimator above is a function of sample means, so a resample's
# index is a function of the weighted means ``(c @ F) / N`` of a per-row
# feature matrix ``F``. The features do not depend on the resample. The
# bootstrap builds ``F`` once per slice and gets all resamples from one matrix
# product, instead of gathering ``N`` rows per resample.
#
# The raw-moment variance below relies on ``A`` and ``B`` being standardized to
# mean 0 and variance 1 before the estimators run (see
# ``jaxgsa.sobol._analyze._separate_output_values``). Without that, the
# difference ``E[x^2] - E[x]^2`` would lose digits for large output means.
# Where an estimator can use a difference feature (``B (AB_j - A)``,
# ``(A - AB_j)^2``), it does, so an inert input reads exactly 0 wherever
# ``inv_var`` is finite (Lean: ``JaxgsaLean.Float.isZero_mul_div_iff``). The
# resample kernel receives the standardized outputs as finished arrays, so
# no fused rewrite reaches these differences (measured: 1200 of 1200 inert
# Jansen ``ST`` draws were exactly 0, in float32 and in float64).
#
# A raw-moment variance is a difference of two rounded means, so it can round
# below zero or to a tiny positive number. This happens when the exact
# variance of a resample is 0, for example when it draws only rows whose A and
# B outputs are all one value. The computed variance is then rounding noise of
# either sign, and ``1 / var`` is about ``+-1e16`` in float64. The point
# estimate's two rules apply here too:
#
# * A variance that divides is used only where it is above zero. A zero, a
#   negative value or a NaN gives a NaN index. So a bootstrap draw of the
#   Jansen total order is at least 0 or NaN, like the point estimate (Lean:
#   ``JaxgsaLean.Float.zero_le_jansenTotal_of_moment`` and
#   ``JaxgsaLean.Float.zero_le_jansenTotal_of_moment_flush``).
# * An exact test finds the resamples whose denominator is zero in exact
#   arithmetic, and gives them a NaN index. The test is part of the same
#   matrix product, see :func:`_test_features`.
#
# ``finalize`` therefore takes the count-weighted sums ``C @ F``, not the
# means. It divides the moment columns by ``N`` itself, and it compares the
# test columns with 0 and ``N`` before any division. A mean would not do:
# XLA compiles ``x / N`` as ``x * fl(1 / N)``, and ``N * fl(1 / N)`` is not 1
# for every ``N`` (it is ``1 - 2**-53`` for ``N = 49`` in float64).

_N_SCALAR_COLUMNS = 5
"""Leading feature columns: ``A``, ``B``, ``A^2``, ``B^2`` and ``A B``."""

_INV_VAR_ESTIMATORS = ("saltelli-jansen", "jansen", "mauntz-kucherenko")
"""Estimators whose first and total orders divide by :func:`_moment_inv_var`."""

_PAIR_ESTIMATORS = ("janon-monod", "martinez")
"""Estimators whose denominators are variances of ``A``, ``B`` and ``AB_j``."""


def max_exact_count(dtype: jnp.dtype) -> int:
    """Return the largest ``N`` for which every count sum of the exact test is exact.

    Every integer up to ``2**p`` is exact in a float format with ``p`` bits
    of precision: ``2**11`` in float16, ``2**8`` in bfloat16, ``2**24`` in
    float32 and ``2**53`` in float64.

    Args:
        dtype: Floating dtype of the outputs and of the count matrix.

    Returns:
        The limit on ``N``.
    """
    return 2 ** (int(jnp.finfo(dtype).nmant) + 1)


MomentFeatures = Callable[[Array, Array, Array, Array | None], Array]
MomentFinalize = Callable[[Array, Array | None, int], tuple[Array, Array, Array | None]]


def check_exact_count(n: int, dtype: jnp.dtype) -> None:
    """Refuse a resample size whose count sums the exact test cannot hold.

    The test reads sums of resample counts, which are integers from 0 to
    ``n``. Every such integer is exact in the output dtype while ``n`` is at
    most :func:`max_exact_count` (``2**24`` in float32, ``2**53`` in float64,
    and much less in float16 and bfloat16). Above that, a sum can
    round to ``n`` or away from it, and the test can miss a resample with a
    zero denominator or flag one without.

    Args:
        n: Number of base points, ``N``.
        dtype: Dtype of the outputs and of the count matrix.

    Raises:
        ValueError: If ``n`` is above the limit for ``dtype``.
    """
    limit = max_exact_count(dtype)
    if n > limit:
        raise ValueError(
            f"The Sobol bootstrap needs base_n <= {limit} in {jnp.dtype(dtype).name}, "
            f"got base_n={n}. It counts how often each base point is drawn, and "
            "above this size the counts are not exact in this dtype, so it cannot "
            "tell exactly which resamples have a zero variance. Pass float64 "
            "outputs (jax.config.update('jax_enable_x64', True)), or run without "
            "n_bootstrap."
        )


def _scalar_features(A: Array, B: Array) -> list[Array]:
    return [A[:, None], B[:, None], (A**2)[:, None], (B**2)[:, None], (A * B)[:, None]]


def _blocks_saltelli_jansen(A: Array, AB: Array, B: Array, BA: Array | None) -> list[Array]:
    return [B[:, None] * (AB - A[:, None]), (A[:, None] - AB) ** 2]


def _blocks_jansen(A: Array, AB: Array, B: Array, BA: Array | None) -> list[Array]:
    return [(B[:, None] - AB) ** 2, (A[:, None] - AB) ** 2]


def _blocks_mauntz_kucherenko(A: Array, AB: Array, B: Array, BA: Array | None) -> list[Array]:
    return [B[:, None] * (AB - A[:, None]), A[:, None] * (A[:, None] - AB)]


def _blocks_pair(A: Array, AB: Array, B: Array, BA: Array | None) -> list[Array]:
    return [AB, AB**2, B[:, None] * AB, A[:, None] * AB]


def _blocks_azzini_rosati(A: Array, AB: Array, B: Array, BA: Array | None) -> list[Array]:
    assert BA is not None
    u = AB - A[:, None]
    v = B[:, None] - BA
    # (u - v)^2, not u^2 + v^2: ST = S1 + mean((u - v)^2) / den keeps S1 <= ST
    # in floating point wherever ST is not NaN, as in _azzini_rosati (Lean:
    # JaxgsaLean.Float.azziniFirst_le_azziniTotal_of_weighted).
    return [u * v, (u - v) ** 2, (A - B)[:, None] ** 2 + (BA - AB) ** 2]


_MOMENT_BLOCKS: dict[str, Callable[[Array, Array, Array, Array | None], list[Array]]] = {
    "saltelli-jansen": _blocks_saltelli_jansen,
    "jansen": _blocks_jansen,
    "mauntz-kucherenko": _blocks_mauntz_kucherenko,
    "janon-monod": _blocks_pair,
    "martinez": _blocks_pair,
    "azzini-rosati": _blocks_azzini_rosati,
}

_N_BLOCKS: dict[str, int] = {
    "saltelli-jansen": 2,
    "jansen": 2,
    "mauntz-kucherenko": 2,
    "janon-monod": 4,
    "martinez": 4,
    "azzini-rosati": 3,
}
"""How many ``(N, D)`` blocks each entry of :data:`_MOMENT_BLOCKS` returns."""


def _value_labels(x: Array) -> Array:
    """Number the distinct values of ``x``: equal values get the same label.

    The labels are ``0, 1, 2, ...`` in sorted order of the values. ``-0`` and
    ``+0`` compare equal, so they get one label. XLA on CPU flushes
    subnormal inputs to zero before it compares, so a subnormal compares
    equal to 0 and gets the label of 0 too; the arithmetic sees it as 0 as
    well. The sort is on the integer bit patterns, which is much faster than
    a float sort on XLA CPU. Equal floats other than these have equal bit
    patterns. A NaN gets a
    label too. A resample that draws only NaN rows then counts as constant,
    and its index is NaN, which a NaN variance gives anyway.

    Args:
        x: Shape ``(N,)``.

    Returns:
        ``int32`` labels in ``[0, N)``, shape ``(N,)``.
    """
    n = x.shape[0]
    canonical = jnp.where(x == 0, jnp.zeros_like(x), x)
    key = jax.lax.bitcast_convert_type(canonical, jnp.dtype(f"int{8 * x.dtype.itemsize}"))
    sorted_key, order = jax.lax.sort_key_val(key, jnp.arange(n, dtype=jnp.int32))
    new_value = (sorted_key[1:] != sorted_key[:-1]).astype(jnp.int32)
    sorted_labels = jnp.cumsum(jnp.concatenate([jnp.zeros(1, jnp.int32), new_value]))
    return jnp.zeros(n, jnp.int32).at[order].set(sorted_labels)


def _n_digits(n: int) -> int:
    """Binary digits of a value label in ``[0, n)``: the bit length of ``n - 1``."""
    return max(1, (n - 1).bit_length())


def _label_digits(x: Array) -> Array:
    """The binary digits of :func:`_value_labels` of each column of ``x``.

    Args:
        x: Shape ``(N,)`` or ``(N, D)``.

    Returns:
        Boolean, shape ``(N, k)`` or ``(N, D * k)`` with the ``k`` digits of
        column ``j`` at ``j * k : (j + 1) * k``.
    """
    n = x.shape[0]
    labels = _value_labels(x) if x.ndim == 1 else jax.vmap(_value_labels, 1, 1)(x)
    digits = (labels[..., None] >> jnp.arange(_n_digits(n), dtype=jnp.int32)) & 1
    return digits.reshape(n, -1).astype(bool)


def _test_blocks(estimator: str, calc_second_order: bool) -> tuple[str, ...]:
    """Name the test column blocks a moment form needs, in feature order.

    ``a_ne_b`` and ``digits_a`` test the pooled variance of A and B, which
    ``S2`` and the Saltelli-Jansen, Jansen and Mauntz-Kucherenko indices
    divide by. Janon-Monod divides by the pooled variance of ``B`` (or
    ``A``) and ``AB_j``, so it needs the digits of both and the ``AB_j !=
    B`` and ``AB_j != A`` columns. Martinez divides by the variances of
    ``B`` (or ``A``) and ``AB_j``, so it needs the digits of all of them.
    Azzini-Rosati needs no block for its own denominator: see
    :func:`_moment_first_total`.

    Args:
        estimator: One of :data:`ESTIMATORS`.
        calc_second_order: Whether the design carries the BA blocks.

    Returns:
        Block names, from ``a_ne_b``, ``digits_a``, ``digits_b``,
        ``ab_ne_a``, ``ab_ne_b`` and ``digits_ab``.
    """
    pooled = calc_second_order or estimator in _INV_VAR_ESTIMATORS
    blocks = ["a_ne_b"] if pooled else []
    if pooled or estimator in _PAIR_ESTIMATORS:
        blocks.append("digits_a")
    if estimator in _PAIR_ESTIMATORS:
        blocks.append("digits_b")
    if estimator == "janon-monod":
        blocks += ["ab_ne_a", "ab_ne_b"]
    if estimator == "martinez":
        blocks.append("digits_ab")
    return tuple(blocks)


def _block_width(block: str, n: int, D: int) -> int:
    """Columns of one test block for ``n`` base points and ``D`` inputs."""
    k = _n_digits(n)
    return {"a_ne_b": 1, "digits_a": k, "digits_b": k, "ab_ne_a": D, "ab_ne_b": D}.get(
        block, D * k
    )


def moment_width(estimator: str, calc_second_order: bool, n: int, D: int) -> int:
    """Return ``P``, the number of feature columns of a moment form.

    Args:
        estimator: One of :data:`ESTIMATORS`.
        calc_second_order: Whether the design carries the BA blocks.
        n: Number of base points, ``N``.
        D: Number of input parameters.

    Returns:
        The moment columns plus the test columns.
    """
    blocks = _test_blocks(estimator, calc_second_order)
    tests = sum(_block_width(b, n, D) for b in blocks)
    return _N_SCALAR_COLUMNS + _N_BLOCKS[estimator] * D + tests


def moment_feature_copies(estimator: str) -> int:
    """Return how many copies of the feature matrix its construction holds.

    Janon-Monod and Martinez have a block of digit columns per input, and XLA
    builds it next to the concatenated matrix. The columns of the other
    estimators are written straight into it. Measured from the temporary size
    of the compiled resampler (jax 0.11, CPU).

    Args:
        estimator: One of :data:`ESTIMATORS`.

    Returns:
        2 for the pair estimators, 1 for the others.
    """
    return 2 if estimator in _PAIR_ESTIMATORS else 1


def _test_features(blocks: tuple[str, ...], A: Array, AB: Array, B: Array) -> Array:
    """Feature columns that find the resamples with a zero denominator.

    A variance over the drawn rows is 0 in exact arithmetic if and only if
    every drawn value is the same. A pooled variance of ``u`` and ``v`` is 0
    if and only if, in addition, every drawn row has ``u_n == v_n``. So two
    kinds of 0/1 column suffice. A ``*_ne_*`` column is 1 where two outputs
    differ (a NaN counts as different). A ``digits_*`` block holds the
    binary digits of :func:`_value_labels` of one output, ``k`` columns with
    ``k`` the bit length of ``N - 1``. All drawn labels are equal if and
    only if every digit is the same on all drawn rows.

    The count-weighted sum of a 0/1 column is the number of draws of rows
    with a 1. It is an integer from 0 to ``N``, so it is exact in any
    summation order while ``N`` is within :func:`max_exact_count`. So
    :func:`_exact_zero` can test it for exactly 0 and exactly ``N``. A
    masked max and min over the drawn rows of every slice is exact too, but
    with it the resample kernel took 1.6 to 4.5 times as long for 8 to 32
    output slices (measured at D=8, N=1024, R=1000, for the pooled test).

    Args:
        blocks: From :func:`_test_blocks`.
        A: Model outputs from the A base matrix, shape ``(N,)``.
        AB: Model outputs from each cross-matrix AB_j, shape ``(N, D)``.
        B: Model outputs from the B base matrix, shape ``(N,)``.

    Returns:
        Shape ``(N, q)``, in the dtype of ``A``.
    """
    make = {
        "a_ne_b": lambda: (A != B)[:, None],
        "digits_a": lambda: _label_digits(A),
        "digits_b": lambda: _label_digits(B),
        "ab_ne_a": lambda: AB != A[:, None],
        "ab_ne_b": lambda: AB != B[:, None],
        "digits_ab": lambda: _label_digits(AB),
    }
    return jnp.concatenate([make[b]() for b in blocks], axis=1).astype(A.dtype)


class _ExactZero(NamedTuple):
    """Where a resample's denominators are zero in exact arithmetic.

    Attributes:
        pooled: Shape ``(R,)``, for the pooled variance of A and B, or
            ``None`` when nothing divides by it.
        first: Shape ``(R, D)``, for a Janon-Monod or Martinez first order.
        total: Shape ``(R, D)``, for a Janon-Monod or Martinez total order.
    """

    pooled: Array | None
    first: Array | None
    total: Array | None


def _exact_zero(blocks: tuple[str, ...], g: Array, n: int, D: int) -> _ExactZero:
    """Read the count-weighted sums of :func:`_test_features` for each resample.

    Args:
        blocks: From :func:`_test_blocks`.
        g: Count-weighted sums ``C @ F`` of the test columns, not divided by
            ``n``, shape ``(R, q)``.
        n: Number of base points, which is also the total count.
        D: Number of input parameters.

    Returns:
        The :class:`_ExactZero` flags.
    """
    parts: dict[str, Array] = {}
    start = 0
    for block in blocks:
        width = _block_width(block, n, D)
        parts[block] = g[:, start : start + width]
        start += width

    def same(digits: Array) -> Array:
        return jnp.all((digits == 0) | (digits == n), axis=-1)

    pooled = first = total = None
    if "a_ne_b" in parts:
        pooled = (parts["a_ne_b"][:, 0] == 0) & same(parts["digits_a"])
    if "ab_ne_a" in parts:
        first = same(parts["digits_b"])[:, None] & (parts["ab_ne_b"] == 0)
        total = same(parts["digits_a"])[:, None] & (parts["ab_ne_a"] == 0)
    if "digits_ab" in parts:
        constant_ab = same(parts["digits_ab"].reshape(g.shape[0], D, -1))
        first = same(parts["digits_b"])[:, None] | constant_ab
        total = same(parts["digits_a"])[:, None] | constant_ab
    return _ExactZero(pooled, first, total)


def _moment_pooled_var(s: Array) -> Array:
    """Return ``Var(concat(A, B))`` from weighted scalar means ``(R, 5)``, shape ``(R,)``.

    It is the raw-moment difference ``E[x^2] - E[x]^2``, so it can round to
    zero or below.
    """
    pooled_mean = (s[:, 0] + s[:, 1]) / 2.0
    return (s[:, 2] + s[:, 3]) / 2.0 - pooled_mean**2


def _moment_inv_var(s: Array, constant: Array) -> Array:
    """Return ``1 / Var(concat(A, B))`` from weighted scalar means ``(R, 5)``.

    The variance is :func:`_moment_pooled_var`. The result is NaN where that
    difference is not above zero, and where ``constant`` is true. Elsewhere it
    is ``1 / var`` of a positive ``var``. So it is never negative.

    Args:
        s: Weighted means of ``A``, ``B``, ``A^2``, ``B^2`` and ``A B``,
            shape ``(R, 5)``.
        constant: Shape ``(R,)``, :attr:`_ExactZero.pooled`.

    Returns:
        Shape ``(R,)``.
    """
    var = _moment_pooled_var(s)
    return _positive_ratio(jnp.ones_like(var), var, constant)


def _moment_paired_ratio(
    mu: Array, mv: Array, muv: Array, mu2: Array, mv2: Array, zero: Array
) -> Array:
    mean_uv = (mu + mv) / 2.0
    return _positive_ratio(muv - mean_uv**2, (mu2 + mv2) / 2.0 - mean_uv**2, zero)


def _moment_correlation(
    mu: Array, mv: Array, muv: Array, mu2: Array, mv2: Array, zero: Array
) -> Array:
    var_u = mu2 - mu**2
    var_v = mv2 - mv**2
    # Divide only where both variances are above zero. Two negative
    # variances have a positive product, which would pass as a spread.
    product = jnp.where((var_u > 0) & (var_v > 0), var_u * var_v, 0.0)
    return _positive_ratio(muv - mu * mv, jnp.sqrt(product), zero)


def _moment_first_total(estimator: str, m: Array, D: int, zero: _ExactZero) -> tuple[Array, Array]:
    """Map weighted feature means ``(R, P)`` to ``(S1, ST)``, each ``(R, D)``.

    ``m`` holds the scalar and block columns only. ``zero`` holds the exact
    tests from :func:`_exact_zero`.
    """
    s = m[:, :_N_SCALAR_COLUMNS]
    blocks = m[:, _N_SCALAR_COLUMNS:].reshape(m.shape[0], -1, D)
    mA, mB, mA2, mB2 = (s[:, i, None] for i in range(4))
    if estimator == "azzini-rosati":
        # The denominator is a count-weighted mean of squared differences of
        # the standardized outputs, which the resample kernel receives as
        # finished arrays. Equal outputs give a difference of exactly 0, so
        # a resample whose drawn rows all have A == B and BA_j == AB_j gives
        # exactly 0 here, and the ``> 0`` test is the exact test.
        den = blocks[:, 2]
        S1 = _positive_ratio(2.0 * blocks[:, 0], den)
        return S1, S1 + _positive_ratio(blocks[:, 1], den)
    if estimator in _PAIR_ESTIMATORS:
        assert zero.first is not None and zero.total is not None
        mAB, mAB2, mBAB, mAAB = blocks[:, 0], blocks[:, 1], blocks[:, 2], blocks[:, 3]
        ratio = _moment_paired_ratio if estimator == "janon-monod" else _moment_correlation
        return (
            ratio(mB, mAB, mBAB, mB2, mAB2, zero.first),
            1.0 - ratio(mA, mAB, mAAB, mA2, mAB2, zero.total),
        )
    assert zero.pooled is not None
    inv_var = _moment_inv_var(s, zero.pooled)[:, None]
    if estimator == "jansen":
        return 1.0 - 0.5 * blocks[:, 0] * inv_var, 0.5 * blocks[:, 1] * inv_var
    if estimator == "saltelli-jansen":
        return blocks[:, 0] * inv_var, 0.5 * blocks[:, 1] * inv_var
    return blocks[:, 0] * inv_var, blocks[:, 1] * inv_var  # mauntz-kucherenko


def constant_draw_tolerance(n: int, dtype: jnp.dtype) -> float:
    """Return the tolerance of :func:`may_have_zero_denominator`.

    Take a resample whose drawn values all equal ``x``. Its raw-moment
    variance ``E[x^2] - E[x]^2`` is a difference of weighted sums of ``n``
    terms. Each sum has a relative rounding error of at most about ``n u``,
    in any summation order, with ``u`` the unit roundoff. The difference is
    then at most about ``3 n u x^2``. The tolerance is ``4 (n + 4) u``.
    """
    return 2.0 * (n + 4) * float(jnp.finfo(dtype).eps)


def may_have_zero_denominator(
    estimator: str, calc_second_order: bool, sums: Array, n: int, D: int
) -> Array:
    """Whether any resample could have a denominator that is exactly zero.

    This is a cheap one-sided test on the moment columns alone. False means
    that no resample needs the exact test columns of :func:`_test_features`:
    every computed variance is larger than the rounding error of a zero
    variance (:func:`constant_draw_tolerance`). True means that the exact test
    must decide. A variance that is NaN, or whose mean square is 0, gives a
    NaN index in any case, so it does not count. That is the case for every
    resample of a constant output slice.

    Args:
        estimator: One of :data:`ESTIMATORS`.
        calc_second_order: Whether the design carries the BA blocks.
        sums: Count-weighted sums ``C @ F``, shape ``(R, P)``. Only the moment
            columns are read.
        n: Number of base points, ``N``.
        D: Number of input parameters.

    Returns:
        A boolean scalar.
    """
    m = sums[:, : _N_SCALAR_COLUMNS + _N_BLOCKS[estimator] * D] / n
    tol = constant_draw_tolerance(n, sums.dtype)

    def tiny(mean: Array, square: Array) -> Array:
        return jnp.any((square > 0) & (jnp.abs(square - mean**2) <= tol * square))

    mA, mB, mA2, mB2 = (m[:, i, None] for i in range(4))
    tests = _test_blocks(estimator, calc_second_order)
    found = [jnp.array(False)]
    if "a_ne_b" in tests:
        found.append(tiny((mA + mB) / 2.0, (mA2 + mB2) / 2.0))
    if estimator in _PAIR_ESTIMATORS:
        blocks = m[:, _N_SCALAR_COLUMNS:].reshape(m.shape[0], -1, D)
        mAB, mAB2 = blocks[:, 0], blocks[:, 1]
        if estimator == "janon-monod":
            found.append(tiny((mA + mAB) / 2.0, (mA2 + mAB2) / 2.0))
            found.append(tiny((mB + mAB) / 2.0, (mB2 + mAB2) / 2.0))
        else:
            found += [tiny(mA, mA2), tiny(mB, mB2), tiny(mAB, mAB2)]
    return jnp.any(jnp.stack(found))


def moment_form(
    estimator: str, calc_second_order: bool, D: int, *, exact_test: bool = True
) -> tuple[MomentFeatures, MomentFinalize]:
    """Return the weighted-moment form of a named estimator, for the bootstrap.

    ``features(A, AB, B, BA)`` maps one slice to a per-row feature matrix of
    shape ``(N, P)``. With resample counts ``C`` of shape ``(R, N)``, the
    weighted sums are ``C @ F``, shape ``(R, P)``. ``finalize(sums, cross,
    n)`` maps them to ``(S1, ST, S2)``. ``cross`` is the weighted sum
    ``C``-weighted ``BA.T @ AB``, shape ``(R, D, D)``, when
    ``calc_second_order``, else ``None``. ``n`` is ``N``, the total count of
    every resample. Neither sum is divided by ``N`` before ``finalize``.

    The last columns of ``F`` are the exact tests of :func:`_test_features`.
    A resample whose denominator is zero in exact arithmetic gives NaN, as
    the point estimate does (Lean: ``JaxgsaLean.isDefined``). With ``C`` all
    ones this reproduces the point kernel.

    Args:
        estimator: One of :data:`ESTIMATORS`.
        calc_second_order: Whether the design carries the BA blocks.
        D: Number of input parameters.
        exact_test: Whether ``F`` carries the exact test columns. Without
            them the matrix product is up to 5 times faster, but the result
            is right only where :func:`may_have_zero_denominator` is false.

    Returns:
        The ``(features, finalize)`` pair. ``S2`` is ``None`` when
        ``calc_second_order`` is false.
    """
    blocks_fn = _MOMENT_BLOCKS[estimator]
    n_moments = _N_SCALAR_COLUMNS + _N_BLOCKS[estimator] * D
    tests = _test_blocks(estimator, calc_second_order)

    def features(A: Array, AB: Array, B: Array, BA: Array | None) -> Array:
        cols = _scalar_features(A, B) + blocks_fn(A, AB, B, BA)
        if tests and exact_test:
            cols.append(_test_features(tests, A, AB, B))
        return jnp.concatenate(cols, axis=1)

    def finalize(sums: Array, cross: Array | None, n: int) -> tuple[Array, Array, Array | None]:
        m = sums[:, :n_moments] / n
        if exact_test:
            zero = _exact_zero(tests, sums[:, n_moments:], n, D)
        else:
            never = jnp.zeros((m.shape[0], 1), dtype=bool)
            zero = _ExactZero(never[:, 0], never, never)
        S1, ST = _moment_first_total(estimator, m, D, zero)
        if not calc_second_order:
            return S1, ST, None
        assert cross is not None and zero.pooled is not None
        inv_var = _moment_inv_var(m[:, :_N_SCALAR_COLUMNS], zero.pooled)[:, None, None]
        Vjk = (cross / n - m[:, 4, None, None]) * inv_var
        S2 = Vjk - S1[:, :, None] - S1[:, None, :]
        return S1, ST, S2

    return features, finalize


# ---------------------------------------------------------------------------
# Indices far outside [0, 1], for the warnings of ``analyze``
# ---------------------------------------------------------------------------
#
# A and B outputs that are nearly, but not exactly, equal pass the exact zero
# test, and the index then divides by a tiny variance. Take ``Y = flag + eps *
# x3`` on 32 base points. A resample whose A and B rows all have flag 0 divides
# by about ``eps**2``, while some of its AB rows carry the flag. At ``eps =
# 1e-6`` its Jansen ``ST`` draw is 3.1e11, the exact value to 5 digits. So the
# value is not a rounding error. It is kept, and ``analyze`` warns.

NEAR_CONSTANT_RATIO = 1e-5
"""Share of the output variance below which a denominator counts as nearly 0.

It lies between the shares of nearly constant resamples of ``flag + eps * x3``
(at most 3.3e-12 in float64 and 5.2e-8 in float32, the rounding floor) and the
smallest share of the light-tailed test outputs (3.9e-3). It is not enough
alone: a resample of a heavy-tailed output such as ``1 / x1`` that misses the
largest values has a small share too, and an ordinary index.
:data:`LARGE_INDEX` tells the two apart.
"""

LARGE_INDEX = 10.0
"""Absolute value above which an index counts as far outside its range.

A Sobol index lies in ``[0, 1]``, so an estimate above 10 is wrong by its size
alone. Below that it can be ordinary sampling noise.
"""


def count_near_constant(
    S1: Array, ST: Array, S2: Array | None, pooled: Array, first: Array, total: Array
) -> Array:
    """Count the indices that are large because their denominator is nearly 0.

    An index counts if its denominator is below :data:`NEAR_CONSTANT_RATIO`
    and its absolute value is above :data:`LARGE_INDEX`. An infinite index
    counts and a NaN index does not. ``S2_jk`` divides by the pooled variance
    of A and B and subtracts ``S1_j`` and ``S1_k``, so any of the three
    denominators can make it large. Each pair counts once, symmetrised as
    ``analyze`` reports it.

    Args:
        S1: First-order indices, shape ``(..., D)``.
        ST: Total-order indices, shape ``(..., D)``.
        S2: Second-order indices, shape ``(..., D, D)``, or ``None``.
        pooled: Pooled variance of A and B as a share of the output variance,
            shape ``(...)``.
        first: The share that each ``S1`` divides by, shape ``(..., D)``.
        total: The share that each ``ST`` divides by, shape ``(..., D)``.
            Janon-Monod and Martinez need their own shares although their
            ``S1`` and ``ST`` are at most 2 in absolute value in exact
            arithmetic. A tiny denominator is mostly rounding, and the
            rounded ratio can pass 10 (Janon-Monod ``ST = -53`` in float32).

    Returns:
        The count per leading index, shape ``(...)``.
    """

    def large(x: Array) -> Array:
        return jnp.abs(x) > LARGE_INDEX

    small_first = first < NEAR_CONSTANT_RATIO
    small_total = total < NEAR_CONSTANT_RATIO
    count = jnp.sum((small_first & large(S1)).astype(int) + (small_total & large(ST)), axis=-1)
    if S2 is not None:
        small_pooled = pooled[..., None, None] < NEAR_CONSTANT_RATIO
        small_pair = small_pooled | small_first[..., :, None] | small_first[..., None, :]
        flagged = small_pair & large(0.5 * (S2 + jnp.swapaxes(S2, -1, -2)))
        count = count + jnp.sum(jnp.triu(flagged, 1), axis=(-2, -1))
    return count


def moment_shares(estimator: str, sums: Array, n: int, D: int) -> tuple[Array, Array, Array]:
    """Return ``(pooled, first, total)`` of :func:`count_near_constant` for each resample.

    The bootstrap resamples outputs standardized to variance 1, so a
    denominator is its own share of the output variance. The shares are the
    values that ``finalize`` of :func:`moment_form` divides by, up to rounding.

    Args:
        estimator: One of :data:`ESTIMATORS`.
        sums: Count-weighted sums ``C @ F``, shape ``(R, P)``.
        n: Number of base points, ``N``.
        D: Number of input parameters.

    Returns:
        Shapes ``(R,)``, ``(R, D)`` and ``(R, D)``.
    """
    m = sums[:, : _N_SCALAR_COLUMNS + _N_BLOCKS[estimator] * D] / n
    s = m[:, :_N_SCALAR_COLUMNS]
    blocks = m[:, _N_SCALAR_COLUMNS:].reshape(m.shape[0], -1, D)
    pooled = _moment_pooled_var(s)
    if estimator == "azzini-rosati":
        # The third block is an estimate of 4 Var(Y), see _azzini_rosati.
        return pooled, blocks[:, 2] / 4.0, blocks[:, 2] / 4.0
    if estimator in _PAIR_ESTIMATORS:
        mAB, mAB2 = blocks[:, 0], blocks[:, 1]

        def share(mu: Array, mu2: Array) -> Array:
            if estimator == "janon-monod":
                return (mu2 + mAB2) / 2.0 - ((mu + mAB) / 2.0) ** 2
            # A variance that rounds below 0 gives a NaN draw, so 0 will do.
            return jnp.sqrt(jnp.maximum(mu2 - mu**2, 0.0) * jnp.maximum(mAB2 - mAB**2, 0.0))

        mA, mB, mA2, mB2 = (s[:, i, None] for i in range(4))
        return pooled, share(mB, mB2), share(mA, mA2)
    same = jnp.broadcast_to(pooled[:, None], (m.shape[0], D))
    return pooled, same, same
