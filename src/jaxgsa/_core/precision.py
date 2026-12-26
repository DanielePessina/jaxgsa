"""One place that answers "what float is JAX computing in?".

Nothing in this module is public API. See :mod:`jaxgsa._core`.

jaxgsa computes in whatever precision JAX is configured for, and infers the
dtype from the caller's arrays. There is one exception. On the CPU, the
order-2 HDMR fit of float32 data runs in float64 and returns float32
(:func:`in_float64`, :func:`jaxgsa.hdmr._analyze._fit_dtype`).

jaxgsa never changes the caller's ``jax_enable_x64`` setting and ships no
public wrapper around ``jax.enable_x64()``: the flag has to be set before
JAX creates its first array, so a library call cannot guarantee it runs
first. The one obligation the library takes on in exchange is to never
silently destroy precision. :func:`x64_enabled` and :func:`default_float_dtype`
are the one place that answer decides a warning, a clip bound, or a
tolerance.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.warning_types import JaxgsaWarning

__all__ = [
    "default_float_dtype",
    "float_eps",
    "in_float64",
    "is_traced",
    "runs_on_cpu",
    "unit_clip_bounds",
    "warn_on_float64_downcast",
    "x64_enabled",
]


_T = TypeVar("_T")


def runs_on_cpu(*arrays: Any) -> bool:
    """Report whether a computation on ``arrays`` runs on the CPU.

    Args:
        *arrays: The operands. A traced or a NumPy array has no device, so it
            counts as an array on JAX's default device.

    Returns:
        True when every operand is on the CPU.
    """
    default = jax.config.jax_default_device
    if default is None:
        platforms = {jax.default_backend()}
    else:
        platforms = {default if isinstance(default, str) else default.platform}
    placed = [a for a in arrays if isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer)]
    if placed:
        platforms = {device.platform for a in placed for device in a.devices()}
    return platforms == {"cpu"}


def is_traced(*arrays: Any) -> bool:
    """Report whether a computation on ``arrays`` is traced by a JAX transform.

    Args:
        *arrays: The operands.

    Returns:
        True when an operand is a tracer, and inside ``jit`` and the control
        flow of ``jax.lax`` also when every operand is concrete.
    """
    # JAX stages every operation there, so a fresh constant is a tracer too.
    # ``device_put`` makes one without a compilation.
    return any(isinstance(a, jax.core.Tracer) for a in (*arrays, jax.device_put(0.0)))


@jax.jit
def _narrow(leaves: list[Array]) -> list[Array]:
    """Cast float64 arrays to float32 and int64 arrays to int32."""
    to = {np.dtype(np.float64): jnp.float32, np.dtype(np.int64): jnp.int32}
    return [a.astype(to.get(np.dtype(a.dtype), a.dtype)) for a in leaves]


def in_float64(fn: Callable[..., _T], *arrays: Array) -> _T:
    """Run ``fn`` on float32 arrays in float64 and return float32 results.

    The x64 flag is set for this call only, on this thread, and the caller's
    own setting is back when the call returns.

    With x64 off, call this on concrete arrays only (see :func:`is_traced`).
    JAX transforms and lowers a staged trace (``jit`` and the control flow of
    ``jax.lax``) after the function has returned, when x64 is off again, and it
    then mixes float32 and int32 constants into the float64 trace:
    ``jit(jacfwd(...))`` and ``jacfwd(jit(...))`` raise a dtype error. With
    x64 on, a trace is safe.

    Args:
        fn: Takes ``arrays`` and returns a pytree.
        *arrays: Its float32 operands.

    Returns:
        What ``fn`` returns, with float64 as float32 and int64 as int32.
    """
    operands = [jnp.asarray(a) for a in arrays]
    with jax.enable_x64(True):
        out = fn(*(a.astype(jnp.float64) for a in operands))
        leaves, tree = jax.tree.flatten(out)
        at = [i for i, leaf in enumerate(leaves) if isinstance(leaf, jax.Array)]
        for i, narrow in zip(at, _narrow([leaves[i] for i in at]), strict=True):
            leaves[i] = narrow
    return jax.tree.unflatten(tree, leaves)


def x64_enabled() -> bool:
    """Report whether JAX is configured for double precision.

    Read with ``getattr`` rather than ``jax.config.read``: the reader raises
    for a flag that was never explicitly set, which is the common case.

    Returns:
        True when ``jax_enable_x64`` is on.
    """
    return bool(getattr(jax.config, "jax_enable_x64", False))


def default_float_dtype() -> np.dtype[np.floating[Any]]:
    """Return the float dtype JAX will produce for an unannotated literal.

    Returns:
        ``float64`` under x64, ``float32`` otherwise.
    """
    return np.dtype(np.float64) if x64_enabled() else np.dtype(np.float32)


def float_eps() -> float:
    """Machine epsilon of :func:`default_float_dtype`."""
    return float(np.finfo(default_float_dtype()).eps)


def unit_clip_bounds(clip: float, dtype: Any = None) -> tuple[float, float]:
    """Make a unit-interval clip representable in the dtype it will run in.

    The clip exists to keep a unit coordinate off 0 and 1, because ``ppf(0)``
    and ``ppf(1)`` are infinite. ``1 - clip`` only does that if it is a
    *different number* from 1. At ``clip = 1e-12`` it is not: in float32 the
    spacing below 1.0 is about ``6e-8``, so ``1 - 1e-12`` rounds back to
    exactly 1.0 and the upper half of the clip is a silent no-op — while its
    float64 host twin, computing the same design, clips properly.

    The upper bound is therefore pulled in to the largest value below 1.0 that
    the dtype has, and no further. The lower bound needs no such care: ``1e-12``
    is far above the smallest normal float32, so it is kept exactly, and a
    float32 run stays as close to its float64 twin as float32 allows rather
    than being widened for symmetry.

    Args:
        clip: The nominal clip width, normally
            :data:`jaxgsa._core.sampling.UNIT_CLIP`.
        dtype: The dtype the clipped values will carry. ``None`` reads
            :func:`default_float_dtype`.

    Returns:
        ``(low, high)`` as Python floats, with ``high < 1.0`` in ``dtype``.
    """
    resolved = np.dtype(default_float_dtype() if dtype is None else dtype)
    below_one = float(np.nextafter(resolved.type(1.0), resolved.type(0.0)))
    return clip, min(1.0 - clip, below_one)


def warn_on_float64_downcast(
    method: str, arrays: Mapping[str, Any], *, stacklevel: int = 4
) -> None:
    """Say once that a float64 input is about to be truncated to float32.

    ``jnp.asarray`` on a float64 array with x64 off silently returns float32.
    A caller who went to the trouble of producing double-precision outputs
    then loses them with no signal at all, and reads indices computed at a
    precision they did not ask for. jaxgsa keeps float32 as its default and
    takes on one obligation in exchange: never destroy precision in silence.
    This is that obligation. It is a warning rather than an error because the
    float32 result is degraded, not wrong.

    **The rule.** A float64 dtype on its own is not the signal. NumPy makes
    float64 arrays by default on most platforms, so ``Y = model(X)`` in plain
    NumPy is float64 without the caller ever asking for double precision. A
    warning on the dtype alone would fire on almost every call and tell the
    caller nothing.

    An array is a candidate only when the narrowing **changes its values**:
    cast to float32 and back, and warn if the result does not match the
    original within float32's own resolution (relative tolerance
    ``np.finfo(np.float32).eps``, absolute tolerance zero, NaN matching NaN).
    A round trip through float32 always costs at most half an ulp of float32,
    so any value inside float32's range passes and stays silent. What fails is
    a value float32 genuinely cannot hold: one too large, which becomes
    ``inf``; one too small, which collapses to zero or to a subnormal and
    loses most of its digits. Those are real losses the caller can act on, and
    the dropped last digits of an ordinary double are not.

    The check is one extra pass over the array and one float32 temporary,
    which is small next to the analysis it precedes.

    One warning per analysis, naming every array affected. Per-array warnings
    would repeat the same sentence up to three times for one call.

    Two arrays that reach the preamble are deliberately *not* candidates, and
    the reason is the same for both: their dtype is not the caller's choice,
    so a warning about them names something the caller cannot act on.

    * The input matrix. jaxgsa's own samplers build every design on the host
      in float64, so a call made entirely out of jaxgsa parts would warn on
      every analysis.
    * The companion arrays passed as ``extra``. ``dgsm`` puts a synthetic
      float64 flag column there on its autodiff path — zeros and NaNs, read
      only for finiteness — which has no precision to lose. On its other path
      the array is a real Jacobian, but one the caller almost always built
      alongside ``Y`` and in the same dtype, so ``Y`` speaks for it.

    Args:
        method: Fully qualified analyzer name, for the message.
        arrays: The candidate arrays by the name to use in the message.
        stacklevel: Frames to skip so the warning points at the caller's
            ``analyze()`` call.
    """
    if x64_enabled():
        return
    affected = sorted(name for name, value in arrays.items() if _loses_precision(value))
    if not affected:
        return
    listed = " and ".join(affected)
    plural = "s were" if len(affected) > 1 else " was"
    warnings.warn(
        f"{method}: {listed}{plural} passed as float64, but JAX is configured for "
        "float32, and some values do not survive the cast: they are outside the range "
        "float32 can hold, so they arrive as inf or collapse to zero. This is not a "
        "matter of lost trailing digits. Turn float64 on with "
        'jax.config.update("jax_enable_x64", True), or the jax.enable_x64() '
        "context manager, before the analysis. Rescaling the affected values into "
        "float32's range also works.",
        category=JaxgsaWarning,
        stacklevel=stacklevel,
    )


def _loses_precision(value: Any) -> bool:
    """Report whether narrowing a value to float32 would change it.

    Two conditions, in order. The dtype must already be float64, read off the
    object rather than through ``np.asarray``, because a value with no dtype
    at all — a nested Python list, say — was never in double precision to
    begin with. Then the values must fail a float32 round trip within float32
    resolution; see :func:`warn_on_float64_downcast` for why the dtype alone
    is not enough.

    Args:
        value: A candidate input array.

    Returns:
        True when the array is float64 and holds values float32 cannot carry.
    """
    dtype = getattr(value, "dtype", None)
    if dtype is None or np.dtype(dtype) != np.float64:
        return False
    original = np.asarray(value)
    # The overflow this cast reports is the condition being measured, not a
    # fault, so it must not reach the caller as a second, NumPy-worded warning.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        round_tripped = original.astype(np.float32).astype(np.float64)
    close = np.allclose(
        round_tripped,
        original,
        rtol=float(np.finfo(np.float32).eps),
        atol=0.0,
        equal_nan=True,
    )
    return not bool(close)
