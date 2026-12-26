//! Polynomial chaos refits on row resamples, the Sobol indices of each refit, and the QR fit.
//!
//! The full design is `Phi = Q R0`. A resample that draws row `i` `w[i]` times has the Gram matrix
//! `R0' G R0` with `G = Q' diag(w) Q`. `G` is well conditioned whatever the condition of `Phi`,
//! and its Cholesky factor `G = L L'` keeps the digits that a Cholesky of `Phi' Phi` would lose.

use crate::blas::{
    apply_householder, cholesky, form_householder, gram, householder, lift, multiply, solve, LOWER,
    NO_TRANS, TRANS, UPPER,
};
use crate::par;
use crate::real::Real;
use crate::rows::sum_squares;

/// Outputs and design sizes. `ridge` is NaN for jaxgsa's default rule.
#[derive(Clone, Copy)]
struct Fit<T> {
    n: usize,
    p: usize,
    m: usize,
    d: usize,
    ridge: T,
    pairs: bool,
}

/// Design rows per matrix product.
const ROWS: usize = 256;

/// The leverage of a row stays this far below 1.
const LOO_RIDGE: f64 = 1e-10;

fn default_ridge<T: Real>(share: T) -> T {
    let t = share.clamp(T::MIN_POSITIVE, T::ONE);
    let band_low = T::f(1e-20);
    let band_high = T::f(1e-16);
    if t <= band_low {
        return T::f(1e-12).max_num(T::f(30.0) * t.sqrt());
    }
    let low = T::f(1e-12).max_num(T::f(30.0) * band_low.sqrt()).ln();
    let at = ((t / band_low).ln() / (band_high / band_low).ln()).clamp(T::ZERO, T::ONE);
    (low + at * (T::EPSILON.ln() - low)).exp()
}

/// The ridge of the fit with the factor `r`, and the pivot share that jaxgsa's default rule needs,
/// which is NaN when another rule gives the ridge.
fn ridge_of<T: Real>(ridge: T, r: &[T], p: usize) -> (T, T) {
    if !ridge.is_nan() {
        return (ridge, T::NAN);
    }
    if T::FIXED_RIDGE > T::ZERO {
        return (T::FIXED_RIDGE, T::NAN);
    }
    let share = pivot_share(r, p, T::ZERO);
    (
        default_ridge(share) * sum_squares(r, T::ZERO) / T::usz(p),
        share,
    )
}

/// The smallest `R[j, j]^2` over the squared norm of column `j`. A zero column counts as `empty`.
fn pivot_share<T: Real>(r: &[T], p: usize, empty: T) -> T {
    let mut norm = crate::alloc::filled(p, T::ZERO);
    for i in 0..p {
        for j in i..p {
            let v = r[i * p + j];
            norm[j] = norm[j] + v * v;
        }
    }
    let mut share = T::INF;
    for j in 0..p {
        let own = if norm[j] > T::ZERO {
            let d = r[j * p + j];
            d * d / norm[j]
        } else {
            empty
        };
        if own < share || own.is_nan() {
            share = own;
        }
        if share.is_nan() {
            return share;
        }
    }
    share
}

/// Buffers of one task.
struct Bench<T> {
    count: Vec<T>,
    a: Vec<T>,
    b: Vec<T>,
    l: Vec<T>,
    r: Vec<T>,
    s: Vec<T>,
    x: Vec<T>,
    z: Vec<T>,
    c: Vec<T>,
    c2: Vec<T>,
    total: Vec<T>,
    st: Vec<T>,
    st2: Vec<T>,
    same: Vec<T>,
    mean: Vec<T>,
    scale: Vec<T>,
}

fn bench<T: Real>(g: &Fit<T>) -> Bench<T> {
    let pp = g.p * g.p;
    let pm = g.p * g.m;
    let dm = g.d * g.m;
    Bench {
        count: crate::alloc::filled(g.n, T::ZERO),
        a: crate::alloc::filled(ROWS * g.p, T::ZERO),
        b: crate::alloc::filled(ROWS * g.m, T::ZERO),
        l: crate::alloc::filled(pp, T::ZERO),
        r: crate::alloc::filled(pp, T::ZERO),
        s: crate::alloc::filled(pp, T::ZERO),
        x: crate::alloc::filled(pp, T::ZERO),
        z: crate::alloc::filled(pm, T::ZERO),
        c: crate::alloc::filled(pm, T::ZERO),
        c2: crate::alloc::filled(pm, T::ZERO),
        total: crate::alloc::filled(g.m, T::ZERO),
        st: crate::alloc::filled(dm, T::ZERO),
        st2: crate::alloc::filled(dm, T::ZERO),
        same: crate::alloc::filled(g.m, T::ZERO),
        mean: crate::alloc::filled(g.m, T::ZERO),
        scale: crate::alloc::filled(g.m, T::ZERO),
    }
}

/// `to = scale * from`.
#[inline]
fn copy_scaled<T: Real>(from: &[T], scale: T, to: &mut [T]) {
    for i in 0..to.len() {
        to[i] = scale * from[i];
    }
}

fn identity<T: Real>(p: usize, x: &mut [T]) {
    x.fill(T::ZERO);
    for i in 0..p {
        x[i * p + i] = T::ONE;
    }
}

/// Loads the next `ROWS` drawn rows from row `at` on into `w.a` and `w.b`, each scaled by the root
/// of its count, the outputs without `w.mean`. Returns how many it found and where to go on.
fn load_rows<T: Real>(q: &[T], y: &[T], g: &Fit<T>, at: usize, w: &mut Bench<T>) -> (usize, usize) {
    let mut k = 0usize;
    let mut i = at;
    while i < g.n && k < ROWS {
        // A row that was not drawn must not enter, not even as 0 * NaN.
        if w.count[i] > T::ZERO {
            let s = w.count[i].sqrt();
            copy_scaled(
                &q[i * g.p..(i + 1) * g.p],
                s,
                &mut w.a[k * g.p..(k + 1) * g.p],
            );
            for j in 0..g.m {
                w.b[k * g.m + j] = s * (y[i * g.m + j] * w.scale[j] - w.mean[j]);
            }
            k += 1;
        }
        i += 1;
    }
    (k, i)
}

/// Fills `w.count`, `w.scale`, `w.mean` with the mean of each scaled output in the resample, and
/// `w.same` with 1 for each output that has one value in the whole resample.
fn count_rows<T: Real>(y: &[T], rows: &[i32], g: &Fit<T>, w: &mut Bench<T>) {
    w.count.fill(T::ZERO);
    w.same.fill(T::ONE);
    w.mean.fill(T::ZERO);
    w.scale.fill(T::ZERO);
    let first = rows[0] as usize * g.m;
    for &r in rows {
        let idx = r as usize;
        w.count[idx] = w.count[idx] + T::ONE;
    }
    for i in 0..g.n {
        if w.count[i] == T::ZERO {
            continue;
        }
        for j in 0..g.m {
            let v = y[i * g.m + j];
            if v != y[first + j] {
                w.same[j] = T::ZERO;
            }
            if v.is_finite() && v.abs() > w.scale[j] {
                w.scale[j] = v.abs();
            }
        }
    }
    for scale in w.scale.iter_mut() {
        *scale = if *scale > T::VERY_LARGE {
            T::SCALE_DOWN
        } else {
            T::ONE
        };
    }
    for i in 0..g.n {
        if w.count[i] == T::ZERO {
            continue;
        }
        let share = w.count[i] / T::usz(g.n);
        for j in 0..g.m {
            w.mean[j] = w.mean[j] + share * (y[i * g.m + j] * w.scale[j]);
        }
    }
}

/// Fills `w.l` with the lower triangle of `G` and `w.z` with `Q' diag(count) (Y - mean)`.
fn cross_products<T: Real>(q: &[T], y: &[T], g: &Fit<T>, w: &mut Bench<T>) {
    w.l.fill(T::ZERO);
    w.z.fill(T::ZERO);
    let (p, m) = (g.p, g.m);
    let mut at = 0usize;
    while at < g.n {
        let (k, next) = load_rows(q, y, g, at, w);
        at = next;
        if k == 0 {
            continue;
        }
        gram(TRANS, p, k, T::ONE, &w.a, p, T::ONE, &mut w.l, p);
        multiply(
            TRANS,
            NO_TRANS,
            p,
            m,
            k,
            T::ONE,
            &w.a,
            p,
            &w.b,
            m,
            T::ONE,
            &mut w.z,
            m,
        );
    }
}

/// `z += L^-1 Q' diag(count) (Y - mean - Q L^-T z)`.
fn refine<T: Real>(q: &[T], y: &[T], g: &Fit<T>, w: &mut Bench<T>) {
    let (p, m) = (g.p, g.m);
    w.c.copy_from_slice(&w.z);
    solve(LOWER, TRANS, &w.l, p, &mut w.c, m);
    w.c2.fill(T::ZERO);
    let mut at = 0usize;
    while at < g.n {
        let (k, next) = load_rows(q, y, g, at, w);
        at = next;
        if k == 0 {
            continue;
        }
        multiply(
            NO_TRANS,
            NO_TRANS,
            k,
            m,
            p,
            -T::ONE,
            &w.a,
            p,
            &w.c,
            m,
            T::ONE,
            &mut w.b,
            m,
        );
        multiply(
            TRANS,
            NO_TRANS,
            p,
            m,
            k,
            T::ONE,
            &w.a,
            p,
            &w.b,
            m,
            T::ONE,
            &mut w.c2,
            m,
        );
    }
    solve(LOWER, NO_TRANS, &w.l, p, &mut w.c2, m);
    for i in 0..w.z.len() {
        w.z[i] = w.z[i] + w.c2[i];
    }
}

/// `1 / (|L^-1|_1 |L^-1|_inf)`, which is at most the smallest eigenvalue of `G`.
fn margin<T: Real>(p: usize, w: &mut Bench<T>) -> T {
    identity(p, &mut w.x);
    solve(LOWER, NO_TRANS, &w.l, p, &mut w.x, p);
    let mut columns = crate::alloc::filled(p, T::ZERO);
    let mut widest = T::ZERO;
    for i in 0..p {
        let mut across = T::ZERO;
        for j in 0..i + 1 {
            let v = w.x[i * p + j].abs();
            across = across + v;
            columns[j] = columns[j] + v;
        }
        widest = widest.max_nan(across);
    }
    let mut tallest = T::ZERO;
    for v in columns {
        tallest = tallest.max_nan(v);
    }
    T::ONE / (widest * tallest)
}

/// Fills `w.c` with the coefficients for ridge `lam`, and `w.x` with the factor of `I + lam S`.
fn coefficients<T: Real>(g: &Fit<T>, lam: T, w: &mut Bench<T>) -> bool {
    copy_scaled(&w.s, lam, &mut w.x);
    for i in 0..g.p {
        w.x[i * g.p + i] = w.x[i * g.p + i] + T::ONE;
    }
    if !cholesky(&mut w.x, g.p) {
        return false;
    }
    w.c.copy_from_slice(&w.z);
    solve(LOWER, NO_TRANS, &w.x, g.p, &mut w.c, g.m);
    solve(LOWER, TRANS, &w.x, g.p, &mut w.c, g.m);
    solve(UPPER, NO_TRANS, &w.r, g.p, &mut w.c, g.m);
    true
}

/// Squares the coefficients into `w.c2`, sums them without the constant term into `w.total` and,
/// per input, over the terms that hold the input into `w.st`, `(d, m)`.
fn partial_variances<T: Real>(active: &[u8], g: &Fit<T>, w: &mut Bench<T>) {
    for i in 0..w.c.len() {
        w.c2[i] = w.c[i] * w.c[i];
    }
    w.total.fill(T::ZERO);
    w.st.fill(T::ZERO);
    for k in 1..g.p {
        for i in 0..g.m {
            let v = w.c2[k * g.m + i];
            w.total[i] = w.total[i] + v;
            for j in 0..g.d {
                if active[k * g.d + j] != 0 {
                    w.st[j * g.m + i] = w.st[j * g.m + i] + v;
                }
            }
        }
    }
}

/// The largest difference between the total indices in `w.st2` and those of the partial variances.
fn largest_move<T: Real>(g: &Fit<T>, w: &Bench<T>) -> T {
    let mut ratio = T::ZERO;
    for i in 0..w.st.len() {
        let moved = (w.st2[i] - w.st[i] / w.total[i % g.m]).abs();
        if w.same[i % g.m] == T::ZERO && moved.is_finite() && moved > ratio {
            ratio = moved;
        }
    }
    ratio
}

/// Writes S1, ST and the Shapley effects, each `(m, d)`. With `g.pairs`, S2 `(m, d, d)` follows.
fn write_indices<T: Real>(active: &[u8], g: &Fit<T>, w: &Bench<T>, out: &mut [T]) {
    let md = g.m * g.d;
    let sh = 2 * md;
    let s2 = 3 * md;
    out.fill(T::ZERO);
    for i in 0..g.m {
        for j in 0..g.d {
            out[md + i * g.d + j] = w.st[j * g.m + i];
        }
    }
    for k in 1..g.p {
        let mut held = 0usize;
        let mut low = 0usize;
        let mut high = 0usize;
        for j in 0..g.d {
            if active[k * g.d + j] != 0 {
                if held == 0 {
                    low = j;
                }
                high = j;
                held += 1;
            }
        }
        for j in 0..g.d {
            if active[k * g.d + j] != 0 {
                for i in 0..g.m {
                    out[sh + i * g.d + j] =
                        out[sh + i * g.d + j] + w.c2[k * g.m + i] / T::usz(held);
                }
            }
        }
        if held == 1 {
            for i in 0..g.m {
                out[i * g.d + low] = out[i * g.d + low] + w.c2[k * g.m + i];
            }
        }
        if held == 2 && g.pairs {
            for i in 0..g.m {
                let v = w.c2[k * g.m + i];
                out[s2 + (i * g.d + low) * g.d + high] = out[s2 + (i * g.d + low) * g.d + high] + v;
                out[s2 + (i * g.d + high) * g.d + low] = out[s2 + (i * g.d + high) * g.d + low] + v;
            }
        }
    }
    for i in 0..g.m {
        // A total that is infinite, or below the normal numbers, has lost its digits.
        let usable = w.same[i] != T::ONE && w.total[i] >= T::MIN_POSITIVE && w.total[i] < T::INF;
        let inv = if usable { T::ONE / w.total[i] } else { T::NAN };
        for j in 0..g.d {
            out[i * g.d + j] = out[i * g.d + j] * inv;
            out[md + i * g.d + j] = out[md + i * g.d + j] * inv;
            out[sh + i * g.d + j] = out[sh + i * g.d + j] * inv;
            if g.pairs {
                for k in 0..g.d {
                    out[s2 + (i * g.d + j) * g.d + k] = out[s2 + (i * g.d + j) * g.d + k] * inv;
                }
                out[s2 + (i * g.d + j) * g.d + j] = T::NAN;
            }
        }
    }
}

/// One resample. `out` gets the indices of [`write_indices`], the pivot share, the ridge ratio and
/// the margin. Returns early, with `out` still NaN, when this form of the fit cannot be trusted.
#[allow(clippy::too_many_arguments)]
fn refit<T: Real>(
    q: &[T],
    r0: &[T],
    y: &[T],
    rows: &[i32],
    active: &[u8],
    g: &Fit<T>,
    w: &mut Bench<T>,
    out: &mut [T],
) {
    let p = g.p;
    let last = out.len();
    out.fill(T::NAN);
    count_rows(y, rows, g, w);
    cross_products(q, y, g, w);
    if !cholesky(&mut w.l, p) {
        return;
    }
    let safe = margin(p, w);
    solve(LOWER, NO_TRANS, &w.l, p, &mut w.z, g.m);
    if safe < T::REFINE_BELOW {
        refine(q, y, g, w);
    }
    w.r.copy_from_slice(r0);
    lift(&w.l, &mut w.r, p);
    // The rounding error of `L` is multiplied by the size of the outputs, so they had their mean
    // removed. It comes back without that error: term 0 is 1, so `Y = mean` has the right-hand side
    // `mean R[:, 0]`.
    for j in 0..g.m {
        w.z[j] = w.z[j] + w.mean[j] * w.r[0];
    }
    let (lam, mut share) = ridge_of(g.ridge, &w.r, p);
    // S = X X' with X = R^-T.
    identity(p, &mut w.x);
    solve(UPPER, TRANS, &w.r, p, &mut w.x, p);
    gram(NO_TRANS, p, p, T::ONE, &w.x, p, T::ZERO, &mut w.s, p);
    let mut trace = T::ZERO;
    for i in 0..p {
        trace = trace + w.s[i * p + i];
    }
    // The eigenvalues of S lie between 1 / |R|^2 and its trace.
    let largest = T::ONE + T::f(2.0) * lam * trace;
    let smallest = T::ONE + T::f(2.0) * lam / sum_squares(&w.r, T::ZERO);
    if largest.is_nan() || smallest.is_nan() || largest > T::RIDGE_LIMIT * smallest {
        return;
    }
    // The doubled ridge first, so that the buffers end with the fit itself.
    if !coefficients(g, T::f(2.0) * lam, w) {
        return;
    }
    partial_variances(active, g, w);
    for i in 0..w.st.len() {
        w.st2[i] = w.st[i] / w.total[i % g.m];
    }
    if !coefficients(g, lam, w) {
        return;
    }
    partial_variances(active, g, w);
    let ratio = largest_move(g, w);
    write_indices(active, g, w, &mut out[..last - 3]);
    if share.is_nan() {
        lift(&w.x, &mut w.r, p);
        share = pivot_share(&w.r, p, T::NAN);
    }
    out[last - 3] = share;
    out[last - 2] = ratio;
    out[last - 1] = safe;
}

/// Refits every resample. Returns 0, or 1 when a size does not match.
#[allow(clippy::too_many_arguments)]
pub fn pce<T: Real>(
    y: &[T],
    q: &[T],
    r0: &[T],
    rows: &[i32],
    active: &[u8],
    n: usize,
    p: usize,
    m: usize,
    d: usize,
    pairs: bool,
    ridge: T,
    out: &mut [T],
) -> i32 {
    let g = Fit {
        n,
        p,
        m,
        d,
        ridge,
        pairs,
    };
    let len = m * (if g.pairs { 3 * d + d * d } else { 3 * d }) + 3;
    if n == 0 || p == 0 || m == 0 || d == 0 || rows.is_empty() || !rows.len().is_multiple_of(n) {
        return 1;
    }
    if q.len() != n * p
        || r0.len() != p * p
        || y.len() != n * m
        || active.len() != p * d
        || out.len() != rows.len() / n * len
    {
        return 1;
    }
    // A few resamples per task reuse one set of buffers.
    let per = (rows.len() / n / 64).clamp(1, 16);
    par::for_each_chunk(out, per * len, |t, part| {
        let mut w = bench(&g);
        for i in 0..part.len() / len {
            let r = t * per + i;
            refit(
                q,
                r0,
                y,
                &rows[r * n..(r + 1) * n],
                active,
                &g,
                &mut w,
                &mut part[i * len..(i + 1) * len],
            );
        }
    });
    0
}

/// Fills `phi`, `(n, p)`, with the products of orthonormal polynomials of `x`, `(n, d)`.
pub fn basis<T: Real>(
    x: &[T],
    centre: &[T],
    width: &[T],
    alpha: &[T],
    beta: &[T],
    degrees: &[i32],
    phi: &mut [T],
) -> i32 {
    let d = centre.len();
    if d == 0
        || width.len() != d
        || !alpha.len().is_multiple_of(d)
        || beta.len() != alpha.len()
        || !x.len().is_multiple_of(d)
        || !degrees.len().is_multiple_of(d)
    {
        return 1;
    }
    let n = x.len() / d;
    let p = degrees.len() / d;
    let q = alpha.len() / d;
    if q == 0 || n == 0 || p == 0 || phi.len() != n * p {
        return 1;
    }
    // The places in the table of the inputs that each term holds.
    let mut places: Vec<usize> = Vec::new();
    let mut ends: Vec<usize> = vec![0];
    for k in 0..p {
        for j in 0..d {
            let degree = degrees[k * d + j];
            if degree < 0 || degree as usize >= q {
                return 1;
            }
            if degree > 0 {
                places.push(j * q + degree as usize);
            }
        }
        ends.push(places.len());
    }
    let step = (16384 / p).max(1);
    par::for_each_chunk(phi, step * p, |t, part| {
        let mut table = crate::alloc::filled(d * q, T::ONE);
        for i in 0..part.len() / p {
            let row = t * step + i;
            for j in 0..d {
                let v = (x[row * d + j] - centre[j]) / width[j];
                let mut before = T::ZERO;
                let mut now = T::ONE;
                for k in 0..q - 1 {
                    let next = ((v - alpha[j * q + k]) * now - beta[j * q + k] * before)
                        / beta[j * q + k + 1];
                    table[j * q + k + 1] = next;
                    before = now;
                    now = next;
                }
            }
            for k in 0..p {
                let mut v = T::ONE;
                for at in ends[k]..ends[k + 1] {
                    v = v * table[places[at]];
                }
                part[i * p + k] = v;
            }
        }
    });
    0
}

/// Writes the transpose of `from`, `(n, m)`, to `to`, whose rows start every `step` values.
fn transpose<T: Real>(from: &[T], n: usize, m: usize, step: usize, to: &mut [T]) {
    // Blocks of 32 rows keep the lines of `to` in the cache.
    for block in 0..n.div_ceil(32) {
        for j in 0..m {
            for i in block * 32..n.min(block * 32 + 32) {
                to[j * step + i] = from[i * m + j];
            }
        }
    }
}

/// Replaces the columns of a matrix, given as the rows of `a`, `(p, n)`, by their Householder
/// vectors, and the columns `b`, `(m, n)`, by `Q' b`.
#[allow(clippy::too_many_arguments)]
fn factor<T: Real>(
    a: &mut [T],
    p: usize,
    n: usize,
    b: &mut [T],
    m: usize,
    r: &mut [T],
    z: &mut [T],
    tau: &mut [T],
) -> bool {
    if !householder(a, p, n, tau) {
        return false;
    }
    if m > 0 && !apply_householder(a, p, n, tau, b, m) {
        return false;
    }
    r.fill(T::ZERO);
    for i in 0..p {
        for j in i..p {
            r[i * p + j] = a[j * n + i];
        }
        for j in 0..m {
            z[i * m + j] = b[j * n + i];
        }
    }
    true
}

/// Adds the ridge `lam` to the normal equations of `r c = z`, both replaced.
fn fold_ridge<T: Real>(lam: T, p: usize, m: usize, r: &mut [T], z: &mut [T]) -> bool {
    let mut a = crate::alloc::filled(p * 2 * p, T::ZERO);
    let mut b = crate::alloc::filled(m * 2 * p, T::ZERO);
    transpose(r, p, p, 2 * p, &mut a);
    transpose(z, p, m, 2 * p, &mut b);
    for i in 0..p {
        a[i * 2 * p + p + i] = lam.sqrt();
    }
    let mut tau = crate::alloc::filled(p, T::ZERO);
    factor(&mut a, p, 2 * p, &mut b, m, r, z, &mut tau)
}

/// `z = r c` for an upper triangular `r`, `(p, p)`, and `c`, `(p, m)`.
fn image<T: Real>(r: &[T], c: &[T], p: usize, m: usize) -> Vec<T> {
    let mut z = crate::alloc::filled(p * m, T::ZERO);
    multiply(
        NO_TRANS,
        NO_TRANS,
        p,
        m,
        p,
        T::ONE,
        r,
        p,
        c,
        m,
        T::ZERO,
        &mut z,
        m,
    );
    z
}

/// The margin of each row: `1` minus the squared length of `r^-T phi[i]`.
fn leverage_margins<T: Real>(columns: &[T], r: &[T], p: usize, n: usize) -> Vec<T> {
    let mut x = crate::alloc::copied(columns);
    solve(UPPER, TRANS, r, p, &mut x, n);
    let mut out = crate::alloc::filled(n, T::ZERO);
    for k in 0..p {
        for i in 0..n {
            out[i] = out[i] + x[k * n + i] * x[k * n + i];
        }
    }
    for value in out.iter_mut() {
        *value = T::ONE - *value;
    }
    out
}

/// `y - phi c`, `(n, m)`. The constant term comes off first, so that it does not round the others.
fn misfit<T: Real>(phi: &[T], y: &[T], c: &[T], n: usize, p: usize, m: usize) -> Vec<T> {
    let mut out = crate::alloc::copied(y);
    for i in 0..n {
        for j in 0..m {
            out[i * m + j] = out[i * m + j] - c[j];
        }
    }
    let mut rest = crate::alloc::copied(c);
    rest[..m].fill(T::ZERO);
    multiply(
        NO_TRANS,
        NO_TRANS,
        n,
        m,
        p,
        -T::ONE,
        phi,
        p,
        &rest,
        m,
        T::ONE,
        &mut out,
        m,
    );
    out
}

/// The share of a row in its own prediction, as the divisor of its residual.
fn divisor<T: Real>(margin: T) -> T {
    if margin.is_nan() {
        margin
    } else {
        margin.clamp(T::LEVERAGE_GAP, T::ONE)
    }
}

/// Fills `errors`, `(2, m)`, with the root mean square of the leave-one-out residuals and of the
/// residuals.
#[allow(clippy::too_many_arguments)]
fn fit_errors<T: Real>(
    phi: &[T],
    columns: &[T],
    y: &[T],
    c: &[T],
    r: &[T],
    lam: T,
    floor: bool,
    g: &Fit<T>,
    errors: &mut [T],
) -> bool {
    let (n, p, m) = (g.n, g.p, g.m);
    let residual = misfit(phi, y, c, n, p, m);
    let margins = leverage_margins(columns, r, p, n);
    let mut left = crate::alloc::copied(&residual);
    let mut tight = false;
    for i in 0..n {
        if margins[i] < T::LOO_GATE {
            tight = true;
        }
        for j in 0..m {
            left[i * m + j] = left[i * m + j] / divisor(margins[i]);
        }
    }
    if floor && tight {
        let mean_diagonal = sum_squares(r, T::ZERO) / T::usz(p) - lam;
        let mut r2 = crate::alloc::copied(r);
        let mut c2 = image(r, c, p, m);
        if !fold_ridge(
            (T::f(LOO_RIDGE) * mean_diagonal - lam).max_num(T::ZERO),
            p,
            m,
            &mut r2,
            &mut c2,
        ) {
            return false;
        }
        solve(UPPER, NO_TRANS, &r2, p, &mut c2, m);
        let mut doubled = crate::alloc::copied(r);
        let mut none: Vec<T> = Vec::new();
        if !fold_ridge(lam, p, 0, &mut doubled, &mut none) {
            return false;
        }
        let floored = misfit(phi, y, &c2, n, p, m);
        let floored_margins = leverage_margins(columns, &r2, p, n);
        let doubled_margins = leverage_margins(columns, &doubled, p, n);
        for i in 0..n {
            // The ridge made this margin: it is rounding, or it grows with the ridge.
            if margins[i] < T::f(1000.0) * T::EPSILON || margins[i] < doubled_margins[i] / T::f(1.5)
            {
                for j in 0..m {
                    left[i * m + j] = floored[i * m + j] / divisor(floored_margins[i]);
                }
            }
        }
    }
    errors.fill(T::ZERO);
    for i in 0..n {
        for j in 0..m {
            errors[j] = errors[j] + left[i * m + j] * left[i * m + j];
            errors[m + j] = errors[m + j] + residual[i * m + j] * residual[i * m + j];
        }
    }
    for value in errors.iter_mut().take(2 * m) {
        *value = (*value / T::usz(n)).sqrt();
    }
    true
}

/// Fits the expansion with the design `phi`, `(n, p)`, to the outputs `y`, `(n, m)`.
#[allow(clippy::too_many_arguments)]
pub fn pce_fit<T: Real>(
    y: &[T],
    phi: &[T],
    active: &[u8],
    n: usize,
    p: usize,
    m: usize,
    d: usize,
    pairs: bool,
    ridge: T,
    c: &mut [T],
    out: &mut [T],
    q: &mut [T],
    r0: &mut [T],
) -> i32 {
    let g = Fit {
        n,
        p,
        m,
        d,
        ridge,
        pairs,
    };
    let indices = m * (if g.pairs { 3 * d + d * d } else { 3 * d });
    if p == 0
        || n < p
        || m == 0
        || d == 0
        || y.len() != n * m
        || phi.len() != n * p
        || active.len() != p * d
    {
        return 1;
    }
    if c.len() != p * m
        || out.len() != indices + 2 * m + 2
        || r0.len() != p * p
        || !(q.is_empty() || q.len() == n * p)
    {
        return 1;
    }
    let mut columns = crate::alloc::filled(p * n, T::ZERO);
    transpose(phi, n, p, n, &mut columns);
    let mut a = crate::alloc::copied(&columns);
    let mut mean = crate::alloc::filled(m, T::ZERO);
    let mut w = bench(&g);
    w.same.fill(T::ONE);
    for i in 0..n {
        for j in 0..m {
            mean[j] = mean[j] + y[i * m + j] / T::usz(n);
            if y[i * m + j] != y[j] {
                w.same[j] = T::ZERO;
            }
        }
    }
    let mut b = crate::alloc::filled(m * n, T::ZERO);
    transpose(y, n, m, n, &mut b);
    for j in 0..m {
        for i in 0..n {
            b[j * n + i] = b[j * n + i] - mean[j];
        }
    }
    let mut r = crate::alloc::filled(p * p, T::ZERO);
    let mut z = crate::alloc::filled(p * m, T::ZERO);
    let mut tau = crate::alloc::filled(p, T::ZERO);
    if !factor(&mut a, p, n, &mut b, m, &mut r, &mut z, &mut tau) {
        return 2;
    }
    r0.copy_from_slice(&r);
    if !q.is_empty() {
        if !form_householder(&mut a, p, n, &tau) {
            return 2;
        }
        transpose(&a, p, n, p, q);
    }
    // Term 0 is 1, so `y = mean` has the right-hand side `mean r[:, 0]`.
    for j in 0..m {
        z[j] = z[j] + mean[j] * r[0];
    }
    let (lam, mut share) = ridge_of(ridge, &r, p);
    let floor = ridge.is_nan() && T::FIXED_RIDGE <= T::ZERO;
    if !fold_ridge(lam, p, m, &mut r, &mut z) {
        return 2;
    }
    if !floor {
        share = pivot_share(&r, p, T::NAN);
    }
    solve(UPPER, NO_TRANS, &r, p, &mut z, m);
    c.copy_from_slice(&z);

    // The total indices with twice the ridge, then those of the fit.
    let mut twice = crate::alloc::copied(&r);
    w.c = image(&r, c, p, m);
    if !fold_ridge(lam, p, m, &mut twice, &mut w.c) {
        return 2;
    }
    solve(UPPER, NO_TRANS, &twice, p, &mut w.c, m);
    partial_variances(active, &g, &mut w);
    for i in 0..w.st.len() {
        w.st2[i] = w.st[i] / w.total[i % m];
    }
    w.c.copy_from_slice(c);
    partial_variances(active, &g, &mut w);
    out[indices + 2 * m] = share;
    out[indices + 2 * m + 1] = largest_move(&g, &w);
    write_indices(active, &g, &w, &mut out[..indices]);
    if !fit_errors(
        phi,
        &columns,
        y,
        c,
        &r,
        lam,
        floor,
        &g,
        &mut out[indices..indices + 2 * m],
    ) {
        return 2;
    }
    0
}
