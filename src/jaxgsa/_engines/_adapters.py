"""NumPy functions around the C kernels. :class:`Kernels` binds them to the library.

Outputs in float32 run in float32, and everything else runs in float64.
"""

import ctypes as ct
import os

import numpy as np

# The trap code of a memory request that failed.
_NO_MEMORY = 2


def _step(d, second):
    return 2 * d + 2 if second else d + 2


def _indices(d, second):
    return 2 * d + (d * (d - 1) // 2 if second else 0)


def _columns(Y):
    """Return ``Y`` as a contiguous float32 or float64 array of shape ``(rows, slices)``."""
    Y = np.asarray(Y)
    Y = np.ascontiguousarray(Y, dtype=np.float32 if Y.dtype == np.float32 else np.float64)
    return Y.reshape(Y.shape[0], -1)


def _rows(a):
    """Return the columns of ``a`` as contiguous float64 rows."""
    return np.ascontiguousarray(np.asarray(a, np.float64).T)


def _int32(*arrays):
    """Return the arrays as contiguous int32 arrays."""
    return tuple(np.ascontiguousarray(a, np.int32) for a in arrays)


def _check_range(a, low, high):
    """Raise ValueError unless all values of ``a`` are from ``low`` to ``high - 1``."""
    if a.size and not low <= a.min() <= a.max() < high:
        raise ValueError(f"expected values from {low} to {high - 1}, got {a.min()} to {a.max()}")


def _least(Y):
    """Return the smallest normal number of the type of ``Y``; JAX on a CPU takes less for 0."""
    return float(np.finfo(Y.dtype).tiny)


def _or_nan(value):
    """Return ``value``, or for None the NaN that asks a kernel for its default."""
    return float("nan") if value is None else value


def _workers(limit, jobs):
    """Return how many jobs to hold in memory at a time.

    From one worker per core on, the thread pool is the limit, and no core waits for a batch to
    end.
    """
    return max(jobs, 1) if limit is None or limit >= os.cpu_count() else limit


def _design(Y, d, second):
    """Return ``Y`` as a contiguous float array of shape ``(rows, slices)``."""
    Y = _columns(Y)
    if not Y.size or Y.shape[0] % _step(d, second):
        raise ValueError(f"{Y.shape[0]} rows do not fit a Saltelli design with d={d}")
    return Y


def _pce_indices(flat, m, d, second):
    """Name the indices that the kernel wrote for each fit, ``(R, m (3 d + d^2))``."""
    s1, st, sh, s2 = np.split(flat, np.array([1, 2, 3]) * m * d, axis=1)
    out = {name: a.reshape(-1, m, d) for name, a in (("S1", s1), ("ST", st), ("Sh", sh))}
    return out | {"S2": s2.reshape(-1, m, d, d) if second else None}


def _hdmr_sizes(B, Y, inputs, n_intervals):
    """Return ``(m1, terms)``: the functions per input, and the inputs plus the pairs."""
    m1 = n_intervals + 3
    pairs = 0 if B.shape[1] == m1 * inputs else inputs * (inputs - 1) // 2
    if inputs < 1 or B.shape != (Y.shape[0], m1 * inputs + m1**2 * pairs):
        raise ValueError(f"shapes do not fit: B {B.shape}, Y {Y.shape}, inputs={inputs}")
    return m1, inputs + pairs


class Kernels:
    """The kernels of the compiled engine."""

    def __init__(self, library: ct.CDLL) -> None:
        """Bind the functions to a library.

        Args:
            library: The library, from :func:`jaxgsa._engines._loader.load_library`.
        """
        self._library = library
        self._process = None  # the process of the first call

    def _run(self, name, Y, d, second, *args):
        """Call a Saltelli-design kernel on ``Y``."""
        self._call(name, Y, Y.shape[0] // _step(d, second), d, Y.shape[1], int(second), *args)

    def _call(self, name, Y, *args, may_fail=False):
        """Call one kernel in the precision of ``Y``; arrays become a pointer and a length.

        With ``may_fail``, return whether a factorization failed, which is code 2.
        """
        # A forked process has none of the engine's threads, and would wait for them forever.
        self._process = self._process or os.getpid()
        if self._process != os.getpid():
            raise RuntimeError(
                "engine='rust' was used before this process was forked, and does not work "
                "in the fork. Start processes with the 'spawn' method of multiprocessing."
            )
        kernel = getattr(
            self._library,
            f"{'gsa32' if getattr(Y, 'dtype', None) == np.float32 else 'gsa'}_{name}",
        )
        flat = []
        for a in (Y, *args):
            if isinstance(a, np.ndarray):
                flat += [a.ctypes.data_as(kernel.argtypes[len(flat)]), a.size]
            else:
                flat.append(a)
        code = kernel(*flat)
        trap = self._library.jaxgsa_last_trap_code()
        if trap == _NO_MEMORY:
            raise MemoryError(f"the kernel {name!r} of engine='rust' needs more memory")
        if trap or code and not (may_fail and code == 2):
            raise RuntimeError(f"Rust kernel failed: code {code}, trap {trap}")
        return code == 2

    def scan(self, Y):
        """Describe the columns of ``Y``, ``(N, S)``.

        Returns:
            ``(ok, about)``: whether each row is finite, ``(N,)``, and five numbers per column,
            ``(5, S)``: the lowest and the highest value, the mean, the number of NaN, which the
            range leaves out, and the largest finite size.
        """
        Y = _columns(Y)
        ok, about = np.empty(Y.shape[0], np.uint8), np.empty((Y.shape[1], 5), Y.dtype)
        self._call("scan", Y, Y.shape[0], ok, about)
        return ok.astype(bool), about.T

    def spread(self, Y, mean):
        """Return two variances of each column of ``Y``, ``(N, S)``, as ``(2, S)``.

        They are the variance about ``mean``, the rounded mean from :meth:`scan`, and the variance.
        """
        Y = _columns(Y)
        out = np.empty((Y.shape[1], 2), Y.dtype)
        self._call("spread", Y, Y.shape[0], np.ascontiguousarray(mean, Y.dtype), out)
        return out.T

    def draw_rows(self, seed, count, n, *, first=0, keep=None, shuffled=False):
        """Draw the rows of resamples, ``(count, keep)`` ``int32``.

        Resample ``i`` depends on ``seed`` and ``first + i`` alone, not on the threads or on the
        other resamples of the call.

        Args:
            seed: Seed from 0 to ``2**64 - 1``.
            count: Number of resamples.
            n: Number of rows to draw from.
            first: Number of the first resample.
            keep: Rows of a resample, or None for ``n``.
            shuffled: Draw without replacement, so ``keep=None`` gives a random order of the rows.
        """
        out = np.empty((count, n if keep is None else keep), np.int32)
        self._call("rows", seed, first, n, out.shape[1], int(shuffled), out)
        return out

    def split_seed(self, seed, count):
        """Return the seeds of ``count`` independent streams, as integers."""
        out = np.empty(count, np.uint64)
        self._call("seeds", seed, out)
        return [int(s) for s in out]

    def classes(self, X, rows, n_classes):
        """Split each resample into classes of equal size by each input.

        Args:
            X: Inputs, ``(N, D)``. NaN is the largest value.
            rows: Rows of each resample, ``(R, N)``.
            n_classes: Number of classes ``M``.

        Returns:
            ``(members, sizes)``: the rows of each class, ``(R, D, M, P)`` with ``P`` the largest
            size, and the sizes, ``(M,)``. The spare place of a smaller class holds the row
            after it.
        """
        X = np.ascontiguousarray(X, np.float64)
        rows = np.ascontiguousarray(rows, np.int32)
        n, d = X.shape
        if rows.ndim != 2 or rows.shape[1] != n:
            raise ValueError(f"shapes do not fit: X {X.shape}, rows {rows.shape}")
        sizes = np.diff(np.arange(n_classes + 1, dtype=np.int64) * n // n_classes)
        out = np.empty((rows.shape[0], d, n_classes, int(sizes.max())), np.int32)
        self._call("classes", X, n, rows, n_classes, out.shape[-1], out)
        return out, sizes

    def bins(self, U, edges):
        """Return the class of each value of ``U``, ``(N, D)``.

        The ascending ``edges`` go from 0 to 1. An edge starts a class, 1 is in the last class,
        and a value outside gets -1.
        """
        U = np.ascontiguousarray(U, np.float64)
        out = np.empty(U.shape[::-1], np.int32)
        self._call("bins", U, U.shape[0], np.ascontiguousarray(edges, np.float64), out)
        return out.T

    def intervals(self, draws, *, level, normal=False):
        """Summarize the draws of each index without their NaNs.

        Args:
            draws: Draws, ``(R, Q)``.
            level: Confidence level of the percentile interval.
            normal: Return the standard deviation of the draws instead of the two percentiles.

        Returns:
            ``(ends, mean, dropped)``: the percentiles, or the standard deviation in both places,
            ``(2, Q)``, the mean of the draws, ``(Q,)``, and the number of NaN draws, ``(Q,)``,
            which is 0 where every draw is NaN.
        """
        draws = _columns(draws)
        out = np.empty((draws.shape[1], 4), draws.dtype)
        if out.size:
            self._call("intervals", draws, draws.shape[0], (1 - level) / 2, int(normal), out)
        return out[:, :2].T, out[:, 2], out[:, 3].astype(np.int64)

    def point(self, Y, d, *, second=False):
        """Return ``(S1, ST, S2)`` of shapes ``(d, S)``, ``(d, S)`` and ``(d, d, S)`` (or None).

        ``Y`` is the expanded design output, ``(rows, S)``, in jaxgsa's Saltelli row order.
        """
        Y = _design(Y, d, second)
        s = Y.shape[1]
        out = np.empty((2 * d + (d * d if second else 0), s), Y.dtype)
        self._run("point", Y, d, second, out)
        return out[:d], out[d : 2 * d], out[2 * d :].reshape(d, d, s) if second else None

    def bootstrap(
        self, Y, d, *, second=False, n_bootstrap=1000, seed=0, level=0.95, with_stats=False
    ):
        """Return percentile intervals ``(indices, S, 2)``: S1, ST, then the S2 pairs ``j < k``.

        With ``with_stats``, also return the counts behind jaxgsa's warnings: NaN draws left out of
        S1, ST and S2, then per resample whether it gave one, then per resample its large draws.
        """
        Y = _design(Y, d, second)
        out = np.empty((_indices(d, second), Y.shape[1], 2), Y.dtype)
        stats = np.empty(3 + 2 * n_bootstrap, Y.dtype)
        self._run("bootstrap", Y, d, second, n_bootstrap, seed, level, out, stats)
        if not with_stats:
            return out
        return out, (stats[:3], stats[3 : 3 + n_bootstrap], stats[3 + n_bootstrap :])

    def draws(self, Y, d, counts, *, second=False):
        """Return the bootstrap draws ``(indices, S, R)`` for resample ``counts`` ``(R, n)``."""
        Y = _design(Y, d, second)
        counts = np.ascontiguousarray(counts, dtype=Y.dtype)
        if counts.ndim != 2 or counts.shape[1] != Y.shape[0] // _step(d, second):
            raise ValueError("counts must have one column per design group")
        out = np.empty((_indices(d, second), Y.shape[1], counts.shape[0]), Y.dtype)
        self._run("draws", Y, d, second, counts, out)
        return out

    def borgonovo(
        self,
        Y,
        all_idx,
        groups,
        *,
        grid_size=100,
        bw_factor=None,
        degenerate_tol=0.01,
        degenerate_bw=None,
    ):
        """Return Borgonovo's delta and the given-data S1 of every replicate.

        The arguments are those of jaxgsa's ``_run_delta_kernel``, without ``col_order``.

        Args:
            Y: Outputs ``(N, C)``.
            all_idx: Sample rows of each replicate, ``(R, N)``.
            groups: Pairs ``(cls_idx, counts)``: class members ``(R, Dg, M, P)`` and the number of
                valid members ``(R, Dg, M)`` or ``(R, 1, M)``.
            grid_size: Points of the output grid.
            bw_factor: Bandwidth over standard deviation, or None for the Silverman rule.
            degenerate_tol: Share of the full-sample bandwidth below which a class gets the floor.
            degenerate_bw: The floor as a share of the full-sample bandwidth, or None for the
                default.

        Returns:
            ``(delta, s1, degenerate, floored)`` of shapes ``(R, C, D)``, ``(R, C, D)``, ``(R, C)``
            and ``(C,)``, with the inputs in group order. A column with a non-finite output is NaN.
        """
        Y = _columns(Y)
        rows = np.ascontiguousarray(all_idx, np.int32)
        members = [np.ascontiguousarray(c, dtype=np.int32) for c, _ in groups]
        sizes = [np.ascontiguousarray(n, dtype=np.int64) for _, n in groups]
        layout = np.array(
            [(c.shape[1], n.shape[1], *c.shape[2:]) for c, n in zip(members, sizes)], np.uint64
        )
        d = sum(c.shape[1] for c in members)
        reps, cols = rows.shape[0], Y.shape[1]
        out = np.empty((reps, cols, 2 * d + 2), Y.dtype)
        self._call(
            "borgonovo",
            Y,
            Y.shape[0],
            cols,
            reps,
            d,
            rows,
            layout,
            members[0] if len(members) == 1 else np.concatenate([c.ravel() for c in members]),
            sizes[0] if len(sizes) == 1 else np.concatenate([n.ravel() for n in sizes]),
            grid_size,
            _or_nan(bw_factor),
            degenerate_tol,
            _or_nan(degenerate_bw),
            out,
        )
        return (
            out[..., :d],
            out[..., d : 2 * d],
            out[..., 2 * d] != 0,
            (out[..., 2 * d + 1] != 0).any(axis=0),
        )

    def pce(self, Q, R0, Y, rows, active, *, ridge=None, second=True):
        """Refit a polynomial chaos expansion on row resamples and return each refit's indices.

        Args:
            Q: Orthonormal factor of the full design, ``(N, P)``. Term 0 is the constant.
            R0: Triangular factor of the full design, ``(P, P)``, so that the design is ``Q @ R0``.
            Y: Outputs ``(N, M)``. Its precision is the one the fits run in.
            rows: Sample rows of each resample, ``(R, N)``.
            active: Whether each term holds each input, ``(P, D)``.
            ridge: Tikhonov parameter, or None for jaxgsa's default rule.
            second: Whether to return ``S2``, by far the largest array for many inputs.

        Returns:
            A dict. ``S1``, ``ST`` and ``Sh`` have the shape ``(R, M, D)``, and ``S2`` has ``(R, M,
            D, D)`` or is None without ``second``. ``Sh`` holds the Shapley effects: the variance
            of each term, split equally between its inputs. ``share``, ``ratio`` and ``margin``
            have the shape ``(R,)``. ``share`` is the smallest
            pivot share of the design and ``ratio`` the largest change of a total index when the
            ridge doubles. ``margin`` is a lower bound on the smallest eigenvalue of ``Q' diag(w)
            Q``. Refit a resample by QR when its margin is not above 1e-7 in float64 or 3e-5 in
            float32. A NaN margin, with NaN in the rest, asks for that too.
        """
        Y = _columns(Y)
        Q, R0 = (np.ascontiguousarray(a, dtype=Y.dtype) for a in (Q, R0))
        rows = np.ascontiguousarray(rows, np.int32)
        active = np.ascontiguousarray(active, dtype=np.uint8)
        (n, m), (p, d), r = Y.shape, active.shape, rows.shape[0]
        if Q.shape != (n, p) or R0.shape != (p, p) or rows.shape != (r, n):
            raise ValueError(
                f"shapes do not fit: Q {Q.shape}, R0 {R0.shape}, Y {Y.shape}, "
                f"rows {rows.shape}, P={p}"
            )
        out = np.empty((r, m * d * (3 + d * second) + 3), Y.dtype)
        self._call("pce", Y, Q, R0, rows, active, n, p, m, d, second, _or_nan(ridge), out)
        draws = _pce_indices(out[:, :-3], m, d, second)
        return draws | {"share": out[:, -3], "ratio": out[:, -2], "margin": out[:, -1]}

    def basis(self, X, centre, width, alpha, beta, degrees):
        """Return products of orthonormal polynomials, ``(N, P)``, in the precision of ``X``.

        Args:
            X: Inputs, ``(N, D)``. Input ``j`` enters as ``(X[:, j] - centre[j]) / width[j]``.
            centre: Shift of each input, ``(D,)``.
            width: Scale of each input, ``(D,)``.
            alpha: Recurrence coefficients of each input, ``(D, q)``.
            beta: The others, so that ``t[k+1] = ((x - alpha[k]) t[k] - beta[k] t[k-1]) /
                beta[k+1]``.
            degrees: Degree of each input in each term, ``(P, D)``, below ``q``.
        """
        X = _columns(X)
        tables = (np.ascontiguousarray(a, X.dtype) for a in (centre, width, alpha, beta))
        out = np.empty((X.shape[0], degrees.shape[0]), X.dtype)
        self._call("basis", X, *tables, np.ascontiguousarray(degrees, np.int32), out)
        return out

    def pce_fit(self, Phi, Y, active, *, ridge=None, second=True, factors=True):
        """Fit a polynomial chaos expansion by QR.

        Args:
            Phi: Design matrix, ``(N, P)``. Term 0 is the constant.
            Y: Outputs ``(N, M)``. Its precision is the one the fit runs in.
            active: Whether each term holds each input, ``(P, D)``.
            ridge: Tikhonov parameter, or None for jaxgsa's default rule.
            second: Whether to return ``S2``.
            factors: Whether to return ``Q``. It takes about as long as the fit.

        Returns:
            A dict with the fields of :meth:`pce` for this one fit, without the replicate axis and
            without ``margin``, and ``coefficients`` ``(M, P)``, the leave-one-out error ``loo``
            ``(M,)``, the error ``rmse`` ``(M,)`` and the factors of ``Phi``, ``Q`` ``(N, P)``,
            empty without ``factors``, and ``R0`` ``(P, P)``.
        """
        Y = _columns(Y)
        Phi = np.ascontiguousarray(Phi, Y.dtype)
        active = np.ascontiguousarray(active, np.uint8)
        (n, m), (p, d) = Y.shape, active.shape
        c, q, r0 = (np.empty(shape, Y.dtype) for shape in ((p, m), (n * factors, p), (p, p)))
        n_indices = m * d * (3 + d * second)
        out = np.empty(n_indices + 2 * m + 2, Y.dtype)
        self._call(
            "pce_fit", Y, Phi, active, n, p, m, d, int(second), _or_nan(ridge), c, out, q, r0
        )
        indices = _pce_indices(out[None, :n_indices], m, d, second)
        fields = {name: a[0] for name, a in indices.items() if a is not None}
        loo, rmse = out[n_indices:-2].reshape(2, m)
        return fields | {
            "coefficients": c.T,
            "loo": loo,
            "rmse": rmse,
            "share": out[-2],
            "ratio": out[-1],
            "Q": q,
            "R0": r0,
        }

    def hdmr_basis(self, X, *, n_intervals=2, pairs=True):
        """Return the B-spline bases of every row, ``(N, P + pairs * m1**2)``.

        ``m1 = n_intervals + 3`` is the number of functions of an input.

        Args:
            X: Inputs in [0, 1], ``(N, D)``.
            n_intervals: B-spline intervals per input.
            pairs: Whether the products for the pairs of inputs follow the ``P = m1 * D`` columns
                of the inputs. Column ``f * D + j`` is function ``f`` of input ``j``.
        """
        X = np.ascontiguousarray(X, dtype=np.float64)
        (n, d), m1 = X.shape, n_intervals + 3
        out = np.empty((n, m1 * d + (m1**2 * (d * (d - 1) // 2) if pairs else 0)))
        self._call("hdmr_basis", X, n, d, n_intervals, out)
        return out

    def hdmr_fit(self, B, Y, *, inputs, n_intervals=2, max_iter=100, ridge=1e-6, losses=False):
        """Fit an HDMR expansion of order 1 or 2 in float64.

        Args:
            B: Bases of every row from :meth:`hdmr_basis`.
            Y: Outputs ``(N, M)``.
            inputs: Number of inputs.
            n_intervals: B-spline intervals per input.
            max_iter: Most backfitting sweeps.
            ridge: Relative Tikhonov ridge.
            losses: Whether to measure what the ridge takes from each term.

        Returns:
            A dict, or None if a factorization failed. ``coefficients`` has the shape ``(M, columns
            of B)``. ``Sa``, ``S``, ``gain`` and ``loss`` have the shape ``(M, terms)``: the
            inputs, then the pairs. ``gain`` is the fall of the sum of squares by each term, after
            the terms of the lower order, and ``loss`` the share of the variance that the ridge
            takes from it. ``mean`` has the shape ``(M,)``. ``squares``, ``(3, M)``, holds the sums
            of squares of the outputs about their means, of what the inputs leave and of what all
            terms leave. ``gain`` and ``squares`` are those of the outputs times ``scale``,
            ``(M,)``.
        """
        Y, B = (np.ascontiguousarray(a, dtype=np.float64) for a in (Y, B))
        (n, m), (m1, terms) = Y.shape, _hdmr_sizes(B, Y, inputs, n_intervals)
        c, out = np.empty((B.shape[1], m)), np.empty(4 * m * terms + 5 * m)
        sizes = (n, m, inputs, m1, max_iter, ridge, int(losses))
        if self._call("hdmr_fit", Y, B, *sizes, c, out, may_fail=True):
            return None
        sa, s, gain, loss = out[: 4 * m * terms].reshape(4, m, terms)
        mean, *squares, scale = out[4 * m * terms :].reshape(5, m)
        return {
            **{"coefficients": c.T, "Sa": sa, "S": s, "gain": gain, "loss": loss},
            **{"mean": mean, "squares": np.stack(squares), "scale": scale},
        }

    def hdmr(self, B, Y, rows, *, inputs, n_intervals=2, max_iter=100, ridge=1e-6):
        """Refit an HDMR expansion on row resamples and return the indices of each refit.

        It has order 1 or 2, and runs in float64.

        Args:
            B: Bases of every row from :meth:`hdmr_basis`. Without the pairs, it is an order-1 fit.
            Y: Outputs ``(N, M)``.
            rows: Sample rows of each resample, ``(R, N)``.
            inputs: Number of inputs.
            n_intervals: B-spline intervals per input.
            max_iter: Most backfitting sweeps.
            ridge: Relative Tikhonov ridge.

        Returns:
            ``(Sa, S, ok)`` of shapes ``(R, M, terms)``, ``(R, M, terms)`` and ``(R,)``: the
            inputs, then the pairs. ``Sb`` is ``S - Sa``. Where ``ok`` is False a Cholesky
            factorization failed, the indices are NaN and the caller has to refit that resample. A
            constant or non-finite output is also NaN, with ``ok`` True.
        """
        Y, B = (np.ascontiguousarray(a, dtype=np.float64) for a in (Y, B))
        rows = np.ascontiguousarray(rows, np.int32)
        (n, m), (m1, terms), r = Y.shape, _hdmr_sizes(B, Y, inputs, n_intervals), rows.shape[0]
        if rows.shape != (r, n):
            raise ValueError(f"shapes do not fit: Y {Y.shape}, rows {rows.shape}")
        out = np.empty((r, 2 * m * terms + 1))
        self._call("hdmr", Y, B, rows, n, m, inputs, m1, max_iter, ridge, out)
        sa, s = out[:, :-1].reshape(r, 2, m, terms).swapaxes(0, 1)
        return sa, s, out[:, -1] == 1.0

    def hsic(self, X, Y, perms, *, bandwidth=1.0):
        """Return the HSIC values behind jaxgsa's R2, total index and permutation p-values.

        Args:
            X: Inputs in [0, 1], ``(N, D)``.
            Y: Outputs, scaled so that their squared differences neither overflow nor vanish, ``(N,
                M)``. The kernel runs in float64 for any input, because compressing it needs the
                digits.
            perms: Row permutations of each output, ``(M, B, N)``.
            bandwidth: Multiplier on the median-heuristic width.

        Returns:
            ``(own_y (M,), own_x (D,), raw (M, D), counts (M, D), without (M, D), full (M,))``: the
            HSIC of each output and input with itself, of each output with each input, the number
            of permutations that reach it, and the HSIC of each output with the product of the
            augmented kernels of all inputs but one, and of all inputs. A column with a non-finite
            value gives NaN, with counts of 0.
        """
        Y = _columns(Y).astype(np.float64, copy=False)
        X = np.asarray(X, np.float64)
        perms = np.ascontiguousarray(perms, np.int32)
        (n, m), d, b = Y.shape, X.shape[1], perms.shape[1]
        if X.shape != (n, d) or perms.shape != (m, b, n):
            raise ValueError(f"shapes do not fit: X {X.shape}, Y {Y.shape}, perms {perms.shape}")
        bad_x, bad_y = ~np.isfinite(X).all(axis=0), ~np.isfinite(Y).all(axis=0)
        x, y = (
            np.ascontiguousarray(np.where(bad, 0, a).T, Y.dtype)
            for bad, a in ((bad_x, X), (bad_y, Y))
        )
        out = np.empty(m * (3 * d + 2) + d, Y.dtype)
        self._call("hsic", y, x, perms, n, d, m, b, bandwidth**2, out)
        own_x = np.where(bad_x, np.nan, out[m * (3 * d + 2) :])
        out = out[: m * (3 * d + 2)].reshape(m, -1)
        bad = bad_y[:, None] | bad_x
        raw, counts = (
            np.where(bad, np.nan, out[:, :d]),
            np.where(bad, 0, out[:, d : 2 * d]).astype(np.int32),
        )
        own_y = np.where(bad_y, np.nan, out[:, -1])
        out[bad_y | bad_x.any()] = np.nan
        return own_y, own_x, raw, counts, out[:, 2 * d : 3 * d], out[:, -2]

    def near_ties(self, V, ratio):
        """Return which columns of ``V``, ``(N, C)``, hold mostly near-equal values, ``(C,)``.

        Their median non-zero squared distance is below ``ratio`` times their variance. Values that
        are not finite do not count.
        """
        out = np.empty(V.shape[1], np.int32)
        self._call("near_ties", _rows(V), V.shape[0], ratio, out)
        return out.astype(bool)

    def vkoga_cv(
        self,
        X,
        Y,
        fold,
        gammas,
        ridges,
        *,
        n_folds,
        max_centers,
        workers=None,
        tol_power=5e-8,
        tol_residual=1e-4,
    ):
        """Return the held-out squared errors of jaxgsa's VKOGA grid, ``(G, F, R, S)``.

        Args:
            X: Inputs, ``(N, D)``.
            Y: Centred outputs, ``(N, S)``.
            fold: Fold index of each row, ``(N,)``.
            gammas: Kernel shapes, ``(G,)``.
            ridges: Regularisation values, ``(R,)``.
            n_folds: Number of folds ``F``.
            max_centers: Most centres per fit.
            workers: Most folds to hold in memory at a time, or None for as many as the cores can
                run.
            tol_power: Absolute tolerance on the power function.
            tol_residual: Tolerance on the residual, relative to each output's norm.
        """
        fold = np.ascontiguousarray(fold, np.int32)
        gammas, ridges = (np.ascontiguousarray(a, np.float64).ravel() for a in (gammas, ridges))
        out = np.empty((gammas.size, n_folds, ridges.size, Y.shape[1]))
        x, y = _rows(X), _rows(Y)
        self._call(
            "vkoga_cv",
            x,
            y,
            fold,
            gammas,
            ridges,
            n_folds,
            max_centers,
            _workers(workers, gammas.size * n_folds),
            tol_power,
            tol_residual,
            out,
        )
        return out

    def vkoga_fit(self, X, Y, gamma, ridge, *, max_centers, tol_power=5e-8, tol_residual=1e-4):
        """Return the ``m`` centres of the surrogate and its coefficients ``(m, S)``."""
        cap = min(max_centers, X.shape[0])
        picks, coef = np.empty(cap, np.int32), np.empty((cap, Y.shape[1]))
        self._call(
            "vkoga_fit",
            _rows(X),
            _rows(Y),
            X.shape[0],
            gamma,
            ridge,
            tol_power,
            tol_residual,
            picks,
            coef,
        )
        m = int((picks >= 0).sum())
        return picks[:m], coef[:m]

    def vkoga_eval(self, U, centers, coef, mean, gamma, *, group=1):
        """Return the surrogate at the rows of ``U``, or its means over groups of rows.

        The shape is ``(rows / group, S)``.
        """
        U, coef, mean = (np.ascontiguousarray(a, np.float64) for a in (U, coef, mean))
        out = np.empty((U.shape[0] // group, mean.size))
        self._call("vkoga_eval", U, _rows(centers), coef, mean, U.shape[1], group, gamma, out)
        return out

    def ot(
        self,
        Z,
        rows,
        classes,
        counts,
        *,
        epsilon,
        max_iter,
        tol,
        factors=None,
        standardize=False,
        least=0.0,
        workers=None,
    ):
        """Return the transport cost of a point cloud onto each class, by Sinkhorn iterations.

        Args:
            Z: Points, ``(N, E)``. The kernel runs in float64.
            rows: Rows of each replicate cloud, ``(R, N)``.
            classes: Members of each class as rows of ``Z``, ``(R, G, M, P)``, padded.
            counts: Members per class, ``(R, G, M)``; an empty class costs 0.
            epsilon: Regularisation, relative to twice the total variance.
            max_iter: Most iterations.
            tol: Largest L1 error of the class weights at which an iteration stops.
            factors: Multiplier of each coordinate, ``(E,)``, where 0 leaves it out, or None for 1.
            standardize: Divide each coordinate by its standard deviation over the ``N`` points.
                The factor of a constant coordinate must then be 0.
            least: Twice a total variance below this counts as 0, and its costs are 0.
            workers: Most solves to hold in memory at a time, or None for as many as the cores can
                run.

        Returns:
            ``(cost, advective, error, scale)``: per class, ``(R, G, M)``, the cost, the squared
            distance between the means and the last error, and twice the total variance per
            replicate, ``(R,)``.
        """
        rows, classes, counts = _int32(rows, classes, counts)
        if classes.shape[:-1] != counts.shape or rows.shape != (counts.shape[0], Z.shape[0]):
            raise ValueError(
                f"shapes do not fit: Z {Z.shape}, rows {rows.shape}, "
                f"classes {classes.shape}, counts {counts.shape}"
            )
        factors = (
            np.ones(Z.shape[1]) if factors is None else np.ascontiguousarray(factors, np.float64)
        )
        out, scale = np.empty((3, *counts.shape)), np.empty(len(rows))
        self._call(
            "ot",
            _rows(Z),
            factors,
            rows,
            classes,
            counts,
            Z.shape[0],
            max_iter,
            _workers(workers, counts.size),
            int(standardize),
            epsilon,
            tol,
            least,
            out,
            scale,
        )
        return *out, scale

    def ot1d(self, Y, rows, classes, counts):
        """Return the optimal-transport indices of each output, by joining equal quantiles.

        Args:
            Y: Outputs, ``(N, S)``, whose squares neither overflow nor vanish. The kernel runs in
                float64.
            rows: Rows of each resample, ``(R, N)``.
            classes: Members of each class as rows of ``Y``, ``(R, D, M, P)``, padded with any row.
                The classes of one input split the resample.
            counts: Members per class, ``(R, D, M)``.

        Returns:
            ``(total, advective, diffusive, degenerate)``: three arrays ``(R, S, D)`` and, ``(R,
            S)``, whether the output has no variance in the resample. Its indices are then 0, or
            NaN if the output has a non-finite value.
        """
        rows, classes, counts = _int32(rows, classes, counts)
        if classes.shape[:-1] != counts.shape or rows.shape != (counts.shape[0], Y.shape[0]):
            raise ValueError(
                f"shapes do not fit: Y {Y.shape}, rows {rows.shape}, "
                f"classes {classes.shape}, counts {counts.shape}"
            )
        r, d, m = counts.shape
        out = np.empty((r, Y.shape[1], 3 * d + 1))
        self._call("ot1d", _rows(Y), rows, classes, counts, Y.shape[0], d, m, out)
        return *(out[..., i * d : (i + 1) * d] for i in range(3)), out[..., -1] != 0

    def rank(self, X, Y, rows):
        """Return the rank estimates of the first-order indices on samples of rows, ``(R, S, D)``.

        Args:
            X: Inputs, ``(N, D)``.
            Y: Outputs, ``(N, S)``. The kernel runs in float64. A variance below the smallest
                normal number of the type of ``Y`` counts as 0 and gives NaN.
            rows: Rows of each estimate, ``(R, m)``, all different within one estimate. Tied inputs
                keep the order of these rows.
        """
        rows = np.ascontiguousarray(rows, np.int32)
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"shapes do not fit: X {X.shape}, Y {Y.shape}")
        _check_range(rows, 0, X.shape[0])
        out = np.empty((rows.shape[0], Y.shape[1], X.shape[1]))
        self._call("rank", _rows(Y), _rows(X), rows, X.shape[0], rows.shape[1], _least(Y), out)
        return out

    def pawn(self, Y, classes, rows, *, n_classes, statistic):
        """Return the PAWN indices on resamples of the rows, ``(R, S, D)``.

        Args:
            Y: Outputs, ``(N, S)``. The kernel runs in float64.
            classes: Class of each row for each input, ``(N, D)``; -1 for none.
            rows: Rows of each resample, ``(R, N)``.
            n_classes: Number of classes.
            statistic: ``"median"``, ``"max"`` or ``"mean"`` over the classes with two rows or
                more.
        """
        rows, classes = _int32(rows, np.asarray(classes).T)
        n, code = Y.shape[0], ("median", "max", "mean").index(statistic)
        if rows.shape[1:] != (n,) or classes.shape[1:] != (n,):
            raise ValueError(
                f"shapes do not fit: Y {Y.shape}, classes {classes.T.shape}, rows {rows.shape}"
            )
        _check_range(rows, 0, n)
        _check_range(classes, -1, n_classes)
        out = np.empty((rows.shape[0], Y.shape[1], classes.shape[0]))
        self._call(
            "pawn",
            _rows(Y),
            np.where(classes < 0, n_classes, classes).astype(np.int32),
            rows,
            n,
            n_classes,
            code,
            out,
        )
        return out

    def morris(self, Y, after, before, delta, rows, *, spread=None):
        """Return the Morris measures on resamples of the trajectories.

        Args:
            Y: Outputs of the design, ``(N, S)``. The kernel runs in float64. A variance of the
                effects below the smallest normal number of the type of ``Y`` counts as 0.
            after: Row of ``Y`` with the perturbed point of each effect, ``(r, D)``.
            before: Row with its reference point, ``(r, D)``.
            delta: Step of each effect, ``(r, D)``.
            rows: Trajectories of each resample, ``(R, r)``.
            spread: Number that divides each output, ``(S,)``, or None for 1.

        Returns:
            ``(mu, mu_star, sigma)``, each ``(R, S, D)``.
        """
        delta = np.ascontiguousarray(delta, np.float64)
        after, before, rows = _int32(after, before, rows)
        (r, d), (n, s) = delta.shape, Y.shape
        if after.shape != (r, d) or before.shape != (r, d) or rows.shape[1:] != (r,):
            raise ValueError(
                f"shapes do not fit: after {after.shape}, before {before.shape}, "
                f"delta {delta.shape}, rows {rows.shape}"
            )
        for a, high in ((after, n), (before, n), (rows, r)):
            _check_range(a, 0, high)
        factor = np.ones(s) if spread is None else 1 / np.asarray(spread, np.float64)
        out = np.empty((d, s, 3, rows.shape[0]))
        values = np.ascontiguousarray(Y, np.float64)
        if out.size:
            self._call("morris", values, after, before, delta, factor, rows, d, _least(Y), out)
        return tuple(out[:, :, k].T for k in range(3))

    def efast(self, Y, d, *, omega, harmonics, low):
        """Return the eFAST indices of every search curve.

        Args:
            Y: Outputs, ``(d * n, ...)``: one curve of ``n`` rows per input. The kernel runs in
                float64.
            d: Number of inputs.
            omega: Frequency of the input of a curve.
            harmonics: Number of multiples of ``omega`` that count for ``S1``.
            low: The highest frequency that counts for the other inputs.

        Returns:
            ``(S1, ST, flat)``, each ``(d, S)``. ``flat`` tells whether a curve has no variance:
            its values are equal, or their spread is below the smallest normal number of the type
            of ``Y``. Its indices are NaN.
        """
        least = _least(Y)
        Y = np.ascontiguousarray(Y, np.float64).reshape(Y.shape[0], -1)
        if Y.shape[0] % d:
            raise ValueError(f"{Y.shape[0]} rows do not fit {d} search curves")
        out = np.empty((d, Y.shape[1], 3))
        if out.size:
            self._call("efast", Y, Y.shape[0] // d, d, omega, harmonics, low, least, out)
        return out[..., 0], out[..., 1], out[..., 2] != 0

    def dgsm(self, Y, dfdx, rows, poincare, variances, *, standardize=False):
        """Return the derivative-based measures and the bounds on resamples of the rows.

        Args:
            Y: Outputs, ``(N, S)``.
            dfdx: Their derivatives, ``(N, S, D)``, of the type of ``Y``.
            rows: Rows of each resample, ``(R, N)``.
            poincare: Poincare constant of each input, ``(D,)``.
            variances: Variance of each input, ``(D,)``.
            standardize: Return the measures of the outputs over their standard deviation.

        Returns:
            Four arrays ``(R, S, D)``, which are the mean squared derivative, the mean derivative,
            the upper bound and the lower bound, then the variance of the outputs, ``(R, S)``. It
            is 0 for an output that is constant, or whose variance is below the smallest normal
            number of its type, and the bounds are then NaN.
        """
        Y = _columns(Y)
        n, s = Y.shape
        dfdx, C, V = (np.ascontiguousarray(a, Y.dtype) for a in (dfdx, poincare, variances))
        rows = np.ascontiguousarray(rows, np.int32)
        if dfdx.shape != (n, s, len(C)) or rows.shape[1:] != (n,):
            raise ValueError(
                f"shapes do not fit: Y {Y.shape}, dfdx {dfdx.shape}, rows {rows.shape}"
            )
        _check_range(rows, 0, n)
        out = np.empty((s, len(C), 4, len(rows)), Y.dtype)
        found = np.empty((s, len(rows)), Y.dtype)
        self._call("dgsm", Y, dfdx, rows, C, V, n, int(standardize), out, found)
        return *(np.moveaxis(out[:, :, k], 2, 0) for k in range(4)), found.T

    def kucherenko(self, Y, n, rows, *, closed, total, joint=1):
        """Return the Kucherenko indices on resamples of the base points.

        Args:
            Y: Outputs, ``(blocks * n, S)``: the blocks of the design, ``n`` base points each. The
                kernel runs in float64.
            n: Number of base points.
            rows: Base points of each resample, ``(R, n)``.
            closed: Blocks whose covariance with block 0 gives an index, ``(A,)``.
            total: Blocks whose squared change from block 0 gives an index, ``(B,)``.
            joint: Number of first blocks that sample the joint distribution, 1 or 2. The variance
                is that of all their rows.

        Returns:
            ``(closed, total, variance)``, shapes ``(R, A, S)``, ``(R, B, S)`` and ``(R, S)``. The
            variance is 0 exactly when a resample draws one value only, and its indices are NaN.
        """
        rows, closed, total = _int32(rows, closed, total)
        if n < 1 or Y.shape[0] % n or rows.shape[1:] != (n,):
            raise ValueError(f"shapes do not fit: Y {Y.shape}, rows {rows.shape}, n={n}")
        _check_range(rows, 0, n)
        Y = np.ascontiguousarray(Y, np.float64)
        out = np.empty((closed.size + total.size + 1, Y.shape[1], rows.shape[0]))
        if out.size:
            self._call("kucherenko", Y, n, Y.shape[1], joint, closed, total, rows, out)
        out = out.transpose(2, 0, 1)
        return out[:, : closed.size], out[:, closed.size : -1], out[:, -1]
