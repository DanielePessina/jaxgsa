"""Shared bootstrap confidence-interval helpers.

Every method that reports bootstrap confidence intervals goes through these
helpers, so one convention holds across the package: two-tailed, ``alpha/2``
per tail, a choice between the empirical-quantile and normal-approximation
endpoint rules, and tolerance of NaN draws.

There are two entry points. pce, hdmr and shapley use both. The other bootstrapping
``analyze()`` functions draw their own resamples and use :func:`interval` or
the lower-level ``_bootstrap_ci_endpoints``:

* :func:`bootstrap_draws` runs the row-resample loop: split the key, draw
  row indices, call the caller's fit, collect the result. pce and shapley
  call it. hdmr calls it for a small fit and :func:`bootstrap_draws_host`,
  which makes the same draws in a host loop of eager fits, for a large one.
  pawn keeps its own loop, which draws the same rows from the same key. The
  other methods use their own resamplers.
* :func:`interval` turns the point estimate(s) and the draws
  :func:`bootstrap_draws` produced into ``*_conf`` endpoint arrays and the
  one :class:`~jaxgsa._core.result.CIInfo` record a result carries, so the
  eleven hand-built ``CIInfo(...)`` constructions become one call each.
* :func:`report_dropped_draws` counts the NaN draws an interval leaves out
  and warns once with the count per index field. Every method whose draws
  can be NaN in some resamples calls it after its intervals.

See each function's docstring for the contract, and
:mod:`jaxgsa._core.entry` for the matching convention on the ``key is None``
check: it belongs in ``prepare``'s ``checks=`` tuple, not after ``prepare``
returns.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Collection, Mapping
from functools import partial
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.special import ndtri

from jaxgsa._core import cpu
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.fit_quality import PACKAGE_DIR
from jaxgsa._core.result import CIInfo
from jaxgsa._core.threads import map_blocks
from jaxgsa._core.warning_types import JaxgsaWarning

_T = TypeVar("_T")

# Why a draw is NaN, for a method that resamples rows of (X, Y). The methods
# with another resampling unit, or another cause, pass their own sentence.
DROPPED_DRAW_CAUSE = (
    "A draw is NaN where all the outputs its resample drew in a slice have the "
    "same value, so the index is 0/0 there, or where the resample holds a "
    "non-finite output."
)


def split_key(key: Array, n: int) -> list[Array]:
    """Return the ``n`` keys of ``jax.random.split(key, n)``."""
    words = cpu.threefry_data(key)
    if words is None:
        return list(jax.random.split(key, n))
    return [jax.random.wrap_key_data(k, impl="threefry2x32") for k in cpu.children(words, n)]


def resample_keys(key: Array, n_bootstrap: int) -> Any:
    """Return one key per bootstrap draw, for :func:`draw_rows`.

    Draw ``r`` depends only on ``keys[r]``. Changing the chunk width or the
    memory budget therefore changes no draw. The array of keys costs almost
    nothing, unlike a pre-generated ``(R, N)`` index matrix.

    Args:
        key: The caller's PRNG key.
        n_bootstrap: Number of draws, ``R``.

    Returns:
        For JAX's default generator, a NumPy array of shape ``(R, 2, 2)``: the
        two sub-keys that each draw reads its bits from. They are computed
        without a compiled program, see :mod:`jaxgsa._core.cpu`. For another
        generator, or under a trace, a key array of shape ``(R,)``.
    """
    words = cpu.threefry_data(key)
    if words is None:
        return jax.random.split(key, n_bootstrap)
    return cpu.split_keys(words, n_bootstrap)


def draw_rows(key: Any, n: int) -> Array:
    """Draw ``n`` row indices in ``[0, n)`` with replacement, from one draw key.

    The dtype is ``int32`` on purpose. The default is ``int64`` under x64,
    which doubles the memory of the draw, and gives other rows.

    Args:
        key: One entry of :func:`resample_keys` or :func:`chain_keys`.
        n: Number of rows, ``N``.

    Returns:
        ``jax.random.randint(k, (n,), 0, n, int32)`` for the key ``k`` of the
        draw, shape ``(n,)``.
    """
    if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key) or key.shape != (2, 2):
        return jax.random.randint(key, (n,), 0, n, dtype=jnp.int32)
    # What randint does after it has split its key into these two. The split is
    # most of its compile time, 65 of 110 ms.
    high, low = (
        jax.random.bits(jax.random.wrap_key_data(key[i], impl="threefry2x32"), (n,), jnp.uint32)
        for i in range(2)
    )
    span = jnp.uint32(n)
    shift = jnp.uint32((((2**16 % n) ** 2) % 2**32) % n)  # 2**32 mod n, as randint has it
    return (((high % span) * shift + low % span) % span).astype(jnp.int32)


def _shuffle_rounds(n: int) -> int:
    """Return how many sorts ``jax.random.permutation`` uses for ``n`` items."""
    return int(np.ceil(3 * np.log(max(1, n)) / np.log(2**32 - 1)))


def shuffle_keys(key: Array, count: int, n: int) -> Any:
    """Return one key per permutation of ``n`` items, for :func:`draw_order`.

    Args:
        key: The caller's PRNG key.
        count: Number of permutations.
        n: Number of items.

    Returns:
        A NumPy array of shape ``(count, rounds, 2)`` for JAX's default
        generator, or a key array of shape ``(count,)``, as in
        :func:`resample_keys`.
    """
    words = cpu.threefry_data(key)
    if words is None:
        return jax.random.split(key, count)
    return cpu.shuffle_keys(words, count, _shuffle_rounds(n))


def draw_order(key: Any, n: int) -> Array:
    """Draw a permutation of ``range(n)`` from one entry of :func:`shuffle_keys`.

    Returns:
        ``jax.random.permutation(k, n)`` for the key ``k`` of the draw,
        shape ``(n,)``.
    """
    if key.dtype != jnp.uint32 or key.ndim != 2:
        return jax.random.permutation(key, n)
    # The same sorts by random bits. The splits between them are already made. The items
    # have JAX's default integer type: under x64, int32 makes `rank` 40% slower.
    items = jnp.arange(n)
    for i in range(_shuffle_rounds(n)):
        word = jax.random.wrap_key_data(key[i], impl="threefry2x32")
        _, items = jax.lax.sort_key_val(jax.random.bits(word, (n,), jnp.uint32), items)
    return items


# Compiled temporary bytes per index while a block of rows is drawn together:
# measured 12 for a full block (65 MB of indices use 197 MB) and 22 for a small one.
_DRAW_BYTES_PER_INDEX = 24

# Copies of its operands that one replicate of bootstrap_draws may hold.
_REPLICATE_COPIES = 3


def draw_width(key: Array, n_bootstrap: int, n: int) -> int:
    """Return how many resamples to draw together.

    Drawing them one at a time is 10x to 27x slower for 1000 resamples. A
    block may use a quarter of the memory budget, because the caller holds
    its own arrays next to it. The width changes no draw: for JAX's default
    generator a batch of keys gives the numbers of each key alone. The other
    generators (``rbg``, ``unsafe_rbg``) do not promise that, so their draws
    are made one at a time.

    Args:
        key: The caller's PRNG key. Only its generator is read.
        n_bootstrap: Number of resamples, ``R``.
        n: Number of rows each one draws.

    Returns:
        A width between 1 and ``n_bootstrap``.
    """
    if str(jax.random.key_impl(key)) != "threefry2x32":
        return 1
    width = get_memory_budget() / 4 / (_DRAW_BYTES_PER_INDEX * max(n, 1))  # can be infinite
    return max(1, int(min(n_bootstrap, width)))


def map_draws(draw: Callable[[Array], Array], keys: Any, width: int) -> Array:
    """Run ``draw`` on every key, ``width`` keys at a time.

    A width of 1 uses no ``vmap``, so the numbers are those of ``draw(key)``
    for every generator (see :func:`draw_width`).

    Args:
        draw: Function of one key.
        keys: Keys, from :func:`resample_keys`.
        width: Keys per batch, from :func:`draw_width`.

    Returns:
        The draws, stacked along a new first axis.
    """
    return jax.lax.map(draw, keys, batch_size=width if width > 1 else None)


def draw_row_matrix(key: Array, n_bootstrap: int, n: int) -> Array:
    """Draw all bootstrap resamples as an ``(R, n)`` ``int32`` index matrix.

    Row ``r`` is :func:`draw_rows` of ``resample_keys(key, R)[r]``. The rows
    are drawn in blocks of :func:`draw_width`, so the transient of the random
    bit generator stays inside the memory budget. Use this where the method
    needs the full index matrix. Methods that can chunk should call
    :func:`resample_keys` and :func:`draw_rows` per chunk.

    Args:
        key: The caller's PRNG key.
        n_bootstrap: Number of resamples, ``R``.
        n: Number of rows to draw from, which is also the resample size.

    Returns:
        An ``int32`` array of shape ``(R, n)``.
    """
    return _draw_row_matrix(resample_keys(key, n_bootstrap), n, draw_width(key, n_bootstrap, n))


@partial(jax.jit, static_argnames=("n", "width"))
def _draw_row_matrix(keys: Any, n: int, width: int) -> Array:
    """Draw the rows of :func:`draw_row_matrix`, ``width`` resamples at a time."""
    return map_draws(lambda k: draw_rows(k, n), keys, width)


@partial(jax.jit, static_argnames=("replicate_fn", "static", "budget"))
def _mapped_draws(
    operands: tuple[Array, ...],
    subkeys: Any,
    *,
    replicate_fn: Callable[..., _T],
    static: tuple[tuple[str, Any], ...],
    budget: int | float,
) -> _T:
    """Run the replicates under one cached ``jit`` with a sequential ``lax.map``.

    Args:
        operands: Arrays passed to ``replicate_fn``. The first one sets the
            row count.
        subkeys: One key per replicate, from :func:`chain_keys`.
        replicate_fn: Module-level per-replicate fit.
        static: Hashable keyword arguments for ``replicate_fn``.
        budget: Memory budget in bytes at call time. The fits read it while
            tracing (streamed-versus-single-pass, batch widths), so it is part
            of the cache key and a budget change rebuilds the program. The
            body does not use it.

    Returns:
        The stacked replicate pytree.
    """
    del budget
    N = operands[0].shape[0]
    kwargs = dict(static)

    def _one(sub: Array) -> _T:
        return replicate_fn(draw_rows(sub, N), *operands, **kwargs)

    return jax.lax.map(_one, subkeys)


def chain_keys(key: Array, n_bootstrap: int) -> Any:
    """Return the replicate keys: ``key`` split once per replicate, in order.

    Args:
        key: PRNG key the split chain starts from.
        n_bootstrap: Number of replicates.

    Returns:
        One entry per replicate for :func:`draw_rows`, in the two forms of
        :func:`resample_keys`.
    """
    words = cpu.threefry_data(key)
    if words is None:
        return _split_chain(key, n_bootstrap)
    return cpu.chain_keys(words, n_bootstrap)


@partial(jax.jit, static_argnames=("n_bootstrap",))
def _split_chain(key: Array, n_bootstrap: int) -> Array:
    """Return the keys of :func:`chain_keys` as a key array of shape ``(R,)``."""

    def _next(k: Array, _: None) -> tuple[Array, Array]:
        k, sub = jax.random.split(k)
        return k, sub

    _, subkeys = jax.lax.scan(_next, key, None, length=n_bootstrap)
    return subkeys


_draw_rows_jit = jax.jit(draw_rows, static_argnames=("n",))


def bootstrap_draws(
    key: Array,
    n_bootstrap: int,
    replicate_fn: Callable[..., _T],
    operands: tuple[Array, ...],
    *,
    static: tuple[tuple[str, Any], ...] = (),
    bytes_per_task: int | None = None,
) -> _T:
    """Run ``replicate_fn`` on ``n_bootstrap`` row-resamples and stack the results.

    pce, shapley and a small hdmr fit use this loop. One cached ``jax.jit`` holds a
    sequential ``lax.map`` over the replicates, so the program compiles once
    and a repeat call compiles nothing. Each replicate draws ``N`` row
    indices with replacement from its own key, split from ``key`` in order.
    On the CPU, blocks of replicates run in several threads (see
    :func:`~jaxgsa._core.threads.map_blocks`). Peak memory is still higher than in a
    Python loop, because the streamed fit's row batches unroll under one jit.
    :func:`bootstrap_draws_host` runs the same draws as a host loop.

    Args:
        key: PRNG key. The same key gives the same row draws.
        n_bootstrap: Number of replicates. Must be at least 1.
        replicate_fn: Called as ``replicate_fn(rows, *operands, **static)``
            with the row indices, shape ``(N,)``. It must be a module-level
            function, so the jit cache hits, and it must return the same
            pytree every call.
        operands: Arrays the replicate fit reads. The first one has ``N``
            rows.
        static: Hashable keyword arguments for ``replicate_fn``, as a tuple
            of ``(name, value)`` pairs, for example ``tuple(sorted(d.items()))``.
        bytes_per_task: Working memory of one replicate. The default is three
            times the size of the operands.

    Returns:
        The pytree ``replicate_fn`` returns, with every leaf array gaining a
        new leading axis of length ``n_bootstrap``.
    """
    if bytes_per_task is None:
        bytes_per_task = _REPLICATE_COPIES * sum(a.nbytes for a in operands)
    draws = partial(
        _mapped_draws,
        replicate_fn=replicate_fn,
        static=_hashable_static(static),
        budget=get_memory_budget(),
    )
    return map_blocks(
        draws,
        (tuple(operands),),
        chain_keys(key, n_bootstrap),
        bytes_per_task=bytes_per_task,
    )


def bootstrap_draws_host(
    key: Array,
    n_bootstrap: int,
    replicate_fn: Callable[..., _T],
    operands: tuple[Array, ...],
    *,
    static: tuple[tuple[str, Any], ...] = (),
) -> _T:
    """Run the replicates as a host loop of eager fits, one at a time.

    The draws are the ones :func:`bootstrap_draws` makes: the same key chain
    and the same row indices per replicate. Only the execution differs.
    ``replicate_fn`` runs eagerly, so a fit made of several cached jitted
    steps runs each step on its own, exactly as the point estimate does.
    Each replicate finishes before the next one starts. The peak is then the
    point fit's peak plus one replicate's resampled operands, whatever
    ``n_bootstrap`` is, and the loop compiles nothing the point fit did not
    already compile.

    Use this when the replicate is a multi-pass streamed fit. Traced as one
    program, such a fit unrolls its Python row-batch loops and XLA keeps the
    buffers of every pass live together, so the program's peak is far above
    the eager fit's and its compile cost grows with the number of row
    batches. hdmr uses this loop for that reason, except for a small fit,
    where the jitted loop is faster and its extra memory is small.

    Args:
        key: PRNG key. The same key gives the same row draws as
            :func:`bootstrap_draws`.
        n_bootstrap: Number of replicates. Must be at least 1.
        replicate_fn: Called as ``replicate_fn(rows, *operands, **static)``
            with the row indices, shape ``(N,)``. It must return the same
            pytree every call.
        operands: Arrays the replicate fit reads. The first one has ``N``
            rows.
        static: Keyword arguments for ``replicate_fn``, as a tuple of
            ``(name, value)`` pairs.

    Returns:
        The pytree ``replicate_fn`` returns, with every leaf array gaining a
        new leading axis of length ``n_bootstrap``.
    """
    N = operands[0].shape[0]
    kwargs = dict(static)
    subkeys = chain_keys(key, n_bootstrap)
    outs = []
    for r in range(n_bootstrap):
        out = replicate_fn(_draw_rows_jit(subkeys[r], n=N), *operands, **kwargs)
        # Eager dispatch is asynchronous: without this wait the host would
        # queue the next fits and their buffers would all be live at once.
        outs.append(jax.block_until_ready(out))
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *outs)


def _hashable_static(static: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, Any], ...]:
    """Turn scalar arrays in a static tuple into Python scalars.

    A jit static argument must be hashable. A 0-d JAX or NumPy array, for
    example ``ridge=jnp.asarray(1e-6)``, is not, so it becomes a Python scalar.

    Args:
        static: ``(name, value)`` pairs, possibly nested in tuples.

    Returns:
        The same pairs with every 0-d array replaced by its Python value.
    """

    def fix(value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(fix(v) for v in value)
        if hasattr(value, "ndim") and hasattr(value, "item") and value.ndim == 0:
            return value.item()
        return value

    return fix(static)


def _bootstrap_ci_endpoints(
    estimate: Array,
    draws: Array,
    *,
    conf_level: float,
    ci_method: Literal["quantile", "gaussian"],
) -> tuple[Array, Array]:
    """Convert bootstrap draws into lower and upper endpoint arrays.

    Args:
        estimate: Point estimate the interval is centered on. Used by the
            ``"gaussian"`` method only.
        draws: ``(n_bootstrap, ...)`` bootstrap replicates.
        conf_level: Two-sided confidence level, e.g. ``0.95``.
        ci_method: ``"quantile"`` for the empirical percentile interval, or
            ``"gaussian"`` for the normal-approximation interval.

    Returns:
        A tuple ``(lower, upper)``, each shaped like ``estimate``.
    """
    ends = ci_array(estimate, draws, conf_level=conf_level, ci_method=ci_method)
    return ends[0], ends[1]


@partial(jax.jit, static_argnames=("ci_method",))
def _ci_kernel(
    estimate: Array,
    draws: Array,
    level: Array,
    *,
    ci_method: Literal["quantile", "gaussian"],
) -> Array:
    """Return the ``[lower, upper]`` array of one field, in one compiled program.

    Args:
        estimate: Point estimate the interval is centred on.
        draws: Draws with the resample axis first.
        level: The two percentiles for ``"quantile"``, the z-score for
            ``"gaussian"``. It is not static, so a new confidence level
            compiles nothing.
        ci_method: Endpoint rule (static).

    Returns:
        Shape ``(2, *estimate.shape)``.
    """
    if ci_method == "quantile":
        # Non-parametric: read endpoints directly from the empirical bootstrap
        # distribution.  No normality assumption, but needs enough resamples.
        return jnp.nanpercentile(draws, level, axis=0)
    # Parametric (Gaussian) CI: assumes the bootstrap distribution is normal.
    # CI = estimate +/- z * sigma_boot.  nanstd tolerates degenerate bootstrap
    # resamples that collapse to a single unique value and produce NaN.
    half_width = level * jnp.nanstd(draws, axis=0, ddof=1)
    return jnp.stack([estimate - half_width, estimate + half_width])


def ci_array(
    estimate: Array,
    draws: Array,
    *,
    conf_level: float,
    ci_method: Literal["quantile", "gaussian"],
    like: Any = None,
) -> Array:
    """Return the interval of :func:`_bootstrap_ci_endpoints` as one array.

    Draws in the CPU's memory go through NumPy, the others through one compiled
    program. The two agree to rounding.

    Args:
        estimate: Point estimate the interval is centred on.
        draws: Draws with the resample axis first.
        conf_level: Two-sided confidence level.
        ci_method: Endpoint rule.
        like: An array whose device the interval of NumPy draws goes to, see
            :func:`jaxgsa._core.cpu.put`.

    Returns:
        ``[lower, upper]``, shape ``(2, *estimate.shape)``.
    """
    found = cpu.views(estimate, draws)
    if found is not None:
        ends = cpu.interval_ends(*found, conf_level=conf_level, ci_method=ci_method)
        return cpu.put(ends, like=cpu.placed(draws, like))
    # Split the two-tailed CI: e.g. conf_level=0.95 -> alpha=0.025 per tail.
    alpha = (1.0 - conf_level) / 2.0
    if ci_method == "quantile":
        level = jnp.asarray([alpha * 100, (1.0 - alpha) * 100])
    else:
        # The inverse normal CDF (quantile function): z = Phi^-1(1-alpha/2).
        level = jnp.asarray(ndtri(1.0 - alpha), dtype=draws.dtype)
    return _ci_kernel(estimate, draws, level, ci_method=ci_method)


def interval(
    points: Mapping[str, Array],
    draws: Mapping[str, Array],
    *,
    level: float,
    method: Literal["quantile", "gaussian"],
    n_bootstrap: int,
    keep_replicates: bool,
    like: Any = None,
    shift_draws: bool = False,
) -> tuple[dict[str, Array], CIInfo]:
    """Turn named point estimates and bootstrap draws into ``*_conf`` arrays and a ``CIInfo``.

    Every bootstrapping ``analyze()`` ends its bootstrap branch the same way:
    call :func:`_bootstrap_ci_endpoints` once per index field, ``jnp.stack``
    each ``[lower, upper]`` pair, and hand-build a
    :class:`~jaxgsa._core.result.CIInfo` that repeats ``level``, ``method``
    and ``n_bootstrap`` and conditionally carries the draws. This function is
    that ending, written once.

    Contract:

    * ``points`` and ``draws`` must share the same keys — one key per index
      field the result reports an interval for (``"S1"``, ``"mu_star"``,
      ``"pawn"``, ...). ``draws[name]`` must have a leading axis of length
      ``n_bootstrap`` and otherwise the shape of ``points[name]``.
    * Call it on whatever layout ``points``/``draws`` already carry — the
      caller's own squeezed layout, or the ``(T, K, ...)``-promoted one.
      Nothing here reads a shape or applies :meth:`Context.squeeze
      <jaxgsa._core.entry.Context.squeeze>`; do that to ``points``/``draws``
      *before* calling, exactly as before, and the returned ``conf`` and
      ``ci.replicates`` come back already at that layout. Squeezing after the
      call would need a second pass over ``ci.replicates``, which is a frozen
      dataclass and cannot be edited in place.
    * ``n_bootstrap`` is taken from the caller, not read off ``draws``'
      leading axis, so a caller that drew fewer usable replicates than it
      asked for (a degenerate resample dropped, say) still reports the count
      it asked for, matching every existing ``CIInfo(n_bootstrap=n_bootstrap,
      ...)`` construction.
    * ``ci.replicates`` holds the draws, as JAX arrays, when ``keep_replicates`` is
      ``True``, ``None`` otherwise — the same ``if keep_replicates else
      None`` every call site wrote by hand. They are the raw draws, also
      with ``shift_draws``.

    Args:
        points: Point estimate per index field, keyed by field name.
        draws: Bootstrap draws per index field, same keys as ``points``, each
            with a leading axis of length ``n_bootstrap``.
        level: Two-sided confidence level the interval is drawn at.
        method: Endpoint rule; ``"quantile"`` or ``"gaussian"``.
        n_bootstrap: Number of bootstrap resamples drawn, as recorded on the
            returned ``CIInfo`` (see the contract above).
        keep_replicates: Whether ``ci.replicates`` carries ``draws``.
        like: An array whose device NumPy draws go to, see
            :func:`jaxgsa._core.cpu.put`.
        shift_draws: Shift the draws of a ``"quantile"`` interval so that
            their mean equals the estimate. This is for an index that cannot
            be negative: resampling adds noise that only pushes it upwards.

    Returns:
        ``(conf, ci)``. ``conf`` maps each name in ``points`` to a
        ``(2, ...)`` ``[lower, upper]`` array, ready to assign to the
        result's ``<name>_conf`` field. ``ci`` is the one
        :class:`~jaxgsa._core.result.CIInfo` to store on the result.
    """
    conf = {}
    for name, point in points.items():
        used, device = draws[name], like
        if shift_draws and method == "quantile":
            device = cpu.placed(used, like)
            used = cpu.readable(used)
            used = used - (cpu.readable(mean_of_draws(used)) - cpu.readable(point))
        conf[name] = ci_array(point, used, conf_level=level, ci_method=method, like=device)
    ci = CIInfo(
        level=level,
        method=method,
        n_bootstrap=n_bootstrap,
        replicates={n: cpu.put(v, like=like) for n, v in draws.items()}
        if keep_replicates
        else None,
    )
    return conf, ci


def mean_of_draws(draws: Array) -> Array:
    """Return the mean over the resamples, the first axis, without the NaN draws."""
    host = cpu.view(draws)
    if host is None:
        return jnp.nanmean(draws, axis=0)
    return cpu.put(cpu.nan_mean(host), like=draws)


@partial(jax.jit, static_argnames=("pairs",))
def dropped_draws(draws: Array, *, pairs: bool = False) -> tuple[Array, Array]:
    """Count the NaN draws that a NaN-ignoring interval leaves out.

    The intervals use ``nanpercentile`` and ``nanstd``, so a NaN draw of an
    index is left out and the interval rests on the other draws. An index
    whose draws are all NaN has a NaN interval, so nothing is left out
    silently there, and it is not counted.

    Args:
        draws: Draws with the resample axis first, shape ``(R, ...)``.
        pairs: Whether the last two axes are a symmetric ``(D, D)`` matrix.
            Then only the pairs ``j < k`` count, once each.

    Returns:
        The number of dropped draws, and per resample whether it gave one,
        shape ``(R,)``.
    """
    nan = jnp.isnan(draws)
    dropped = nan & ~jnp.all(nan, axis=0)
    if pairs:
        D = draws.shape[-1]
        dropped = dropped & jnp.triu(jnp.ones((D, D), dtype=bool), 1)
    flat = dropped.reshape(dropped.shape[0], -1)
    return jnp.sum(flat), jnp.any(flat, axis=1)


def count_dropped_draws(draws: Any, *, pairs: bool = False) -> tuple[int, np.ndarray]:
    """Return :func:`dropped_draws` as host values, from NumPy where it can read the draws."""
    host = cpu.view(draws)
    if host is not None:
        return cpu.dropped_draws(host, pairs=pairs)
    count, hit = jax.device_get(dropped_draws(draws, pairs=pairs))
    return int(count), np.asarray(hit)


def warn_dropped_draws(
    method: str,
    counts: Mapping[str, int],
    n_resamples: int,
    n_bootstrap: int,
    *,
    cause: str = DROPPED_DRAW_CAUSE,
) -> None:
    """Warn once that NaN bootstrap draws were left out of the intervals.

    The warning runs under every ``on_invalid`` policy, ``"skip"`` included.
    It reads only the draws, not the outputs, so it is not part of the scans
    that ``"skip"`` turns off.

    Args:
        method: The public function the message speaks for, for example
            ``"jaxgsa.pce.analyze"``. It opens the message.
        counts: Dropped draws per index field, from :func:`dropped_draws`.
        n_resamples: Resamples that gave at least one dropped draw.
        n_bootstrap: Resamples drawn.
        cause: One or two sentences on why a draw of this method is NaN.

    Warns:
        JaxgsaWarning: If any draw was dropped.
    """
    total = sum(counts.values())
    if total == 0:
        return
    parts = ", ".join(f"{name}: {count}" for name, count in counts.items())
    warnings.warn(
        f"{method}: {total} bootstrap draws were NaN and were left out of the "
        f"confidence intervals ({parts}). They come from {n_resamples} of "
        f"{n_bootstrap} resamples. {cause} Each interval uses the draws of its "
        "index that are not NaN.",
        skip_file_prefixes=(PACKAGE_DIR,),
        category=JaxgsaWarning,
    )


def report_dropped_draws(
    method: str,
    draws: Mapping[str, Array],
    n_bootstrap: int,
    *,
    cause: str = DROPPED_DRAW_CAUSE,
    pairs: Collection[str] = (),
) -> None:
    """Count the NaN draws the intervals of ``draws`` leave out, and warn once.

    Call it on the draws the intervals were built from, the mapping passed to
    :func:`interval`. The counts are those of :func:`dropped_draws`, so they
    equal the NaN draws in ``result.ci.replicates`` outside the indices whose
    draws are all NaN, and outside the lower triangle and the diagonal of a
    field named in ``pairs``. NumPy counts draws in the CPU's memory. For the
    others there is one compiled program per field. Nothing reads the outputs.

    Args:
        method: The public function the message speaks for.
        draws: Draws per index field, each with the resample axis first.
        n_bootstrap: Resamples drawn.
        cause: Why a draw of this method is NaN; see :func:`warn_dropped_draws`.
        pairs: Fields whose last two axes are a symmetric ``(D, D)`` matrix,
            such as ``"S2"``.

    Warns:
        JaxgsaWarning: If any draw was dropped.
    """
    counts, hit = {}, np.zeros(n_bootstrap, dtype=bool)
    for name, value in draws.items():
        counts[name], found = count_dropped_draws(value, pairs=name in pairs)
        hit |= found
    warn_dropped_draws(method, counts, int(hit.sum()), n_bootstrap, cause=cause)


def resample_counts(rows: np.ndarray, n: int) -> np.ndarray:
    """Resample counts: ``counts[r, k]`` is how often resample r draws unit k.

    Args:
        rows: Resample indices, shape ``(R, n)``.
        n: Number of resampled units.

    Returns:
        Integer array of shape ``(R, n)``. The counts are exact, so the tests
        on them are exact too. ``counts / n`` are the weights: the mean of any
        per-unit quantity ``x`` over resample ``r`` is ``(counts[r] / n) @ x``.
    """
    counts = np.empty((rows.shape[0], n), dtype=np.int64)
    for r, row in enumerate(rows):
        counts[r] = np.bincount(row, minlength=n)
    return counts
