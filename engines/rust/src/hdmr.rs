//! HDMR refits of order 1 and 2 on row resamples, the ANCOVA indices of each refit, and the fit
//! on the full sample with its bases.

use crate::blas::{
    cholesky, eigen, gram, multiply, solve, symmetric_product, LOWER, NO_TRANS, TRANS,
};
use crate::par;
use crate::real::Real;
use crate::rows::sum_squares;

/// Rows per matrix product.
const HDMR_ROWS: usize = 256;
/// `sqrt(f64.EPSILON)`: jaxgsa's cut for eigenvalues, dead pairs and the least pair ridge.
const ROOT_EPS: f64 = 1.4901161193847656e-8;

/// `n` rows, `d` inputs, `m1` functions per input, `m2` per pair, `p` first-order columns, `k`
/// pair columns, `q = p + k`, `pairs` pairs and `m` outputs.
#[derive(Clone, Copy)]
struct Hdmr {
    n: usize,
    d: usize,
    m1: usize,
    m2: usize,
    p: usize,
    k: usize,
    q: usize,
    pairs: usize,
    m: usize,
    sweeps: usize,
    ridge: f64,
}

/// Buffers of one task.
struct Fitter {
    count: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    colsum: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
    scale: Vec<f64>,
    mean: Vec<f64>,
    shift: Vec<f64>,
    v: Vec<f64>,
    h: Vec<f64>,
    z: Vec<f64>,
    g1: Vec<f64>,
    factor: Vec<f64>,
    c1: Vec<f64>,
    r1: Vec<f64>,
    c: Vec<f64>,
    r: Vec<f64>,
    step: Vec<f64>,
    energy: Vec<f64>,
    vectors: Vec<f64>,
    values: Vec<f64>,
    work: Vec<f64>,
    e: Vec<f64>,
    at: Vec<f64>,
    gt: Vec<f64>,
    blocks: Vec<f64>,
    lam: Vec<f64>,
    x: Vec<f64>,
    rhs: Vec<f64>,
    total: Vec<f64>,
    ht: Vec<f64>,
}

fn fitter(g: &Hdmr) -> Fitter {
    Fitter {
        count: crate::alloc::filled(g.n, 0.0),
        a: crate::alloc::filled(HDMR_ROWS * g.q, 0.0),
        b: crate::alloc::filled(HDMR_ROWS * g.m, 0.0),
        colsum: crate::alloc::filled(g.q, 0.0),
        low: crate::alloc::filled(g.m, 0.0),
        high: crate::alloc::filled(g.m, 0.0),
        scale: crate::alloc::filled(g.m, 0.0),
        mean: crate::alloc::filled(g.m, 0.0),
        shift: crate::alloc::filled(g.m, 0.0),
        v: crate::alloc::filled(g.m, 0.0),
        h: crate::alloc::filled(g.q * g.q, 0.0),
        z: crate::alloc::filled(g.q * g.m, 0.0),
        g1: crate::alloc::filled(g.p * g.p, 0.0),
        factor: crate::alloc::filled(g.d * g.m1 * g.m1, 0.0),
        c1: crate::alloc::filled(g.p * g.m, 0.0),
        r1: crate::alloc::filled(g.p * g.m, 0.0),
        c: crate::alloc::filled(g.p, 0.0),
        r: crate::alloc::filled(g.p, 0.0),
        step: crate::alloc::filled(g.m1, 0.0),
        energy: crate::alloc::filled(g.d, 0.0),
        vectors: crate::alloc::filled(g.p * g.p, 0.0),
        values: crate::alloc::filled(g.p, 0.0),
        work: crate::alloc::filled(34 * g.p, 0.0),
        e: crate::alloc::filled(g.k * g.p, 0.0),
        at: crate::alloc::filled(g.k * g.p, 0.0),
        gt: crate::alloc::filled(g.k * g.k, 0.0),
        blocks: crate::alloc::filled(g.k * g.m2, 0.0),
        lam: crate::alloc::filled(g.pairs, 0.0),
        x: crate::alloc::filled(g.k * g.m, 0.0),
        rhs: crate::alloc::filled(g.k * g.m, 0.0),
        total: crate::alloc::filled(g.q * g.m, 0.0),
        ht: crate::alloc::filled(g.q * g.m, 0.0),
    }
}

/// `to -= by * from`.
#[inline]
fn take(from: &[f64], by: f64, to: &mut [f64]) {
    for i in 0..to.len() {
        to[i] -= by * from[i];
    }
}

/// Counts the rows and fills `w.scale`, `w.mean` and `w.v`.
fn output_moments(y: &[f64], rows: &[i32], g: &Hdmr, w: &mut Fitter) {
    let m = g.m;
    w.count.fill(0.0);
    for &r in rows {
        w.count[r as usize] += 1.0;
    }
    w.low.fill(f64::INFINITY);
    w.high.fill(f64::NEG_INFINITY);
    for i in 0..g.n {
        if w.count[i] > 0.0 {
            for j in 0..m {
                w.low[j] = w.low[j].min_nan(y[i * m + j]);
                w.high[j] = w.high[j].max_nan(y[i * m + j]);
            }
        }
    }
    for j in 0..m {
        let spread = w.high[j] - w.low[j];
        w.scale[j] = if spread > 0.0 && spread.is_finite() {
            2.0f64.powf((-spread.log2().floor() - 1.0).clamp(-1022.0, 1023.0))
        } else {
            1.0
        };
    }
    // The corrected two-pass variance: the second pass also measures the rounding error of the
    // mean.
    let total = g.n as f64;
    w.mean.fill(0.0);
    w.shift.fill(0.0);
    w.v.fill(0.0);
    for i in 0..g.n {
        let c = w.count[i];
        if c > 0.0 {
            for j in 0..m {
                w.mean[j] += c * (y[i * m + j] * w.scale[j]);
            }
        }
    }
    for v in w.mean.iter_mut() {
        *v /= total;
    }
    for i in 0..g.n {
        let c = w.count[i];
        if c > 0.0 {
            for j in 0..m {
                w.shift[j] += c * (y[i * m + j] * w.scale[j] - w.mean[j]);
            }
        }
    }
    for j in 0..m {
        w.mean[j] += w.shift[j] / total;
    }
    for i in 0..g.n {
        let c = w.count[i];
        if c > 0.0 {
            for j in 0..m {
                let e = y[i * m + j] * w.scale[j] - w.mean[j];
                w.v[j] += c * (e * e);
            }
        }
    }
    for j in 0..m {
        // jaxgsa also drops an output whose variance is no normal number in its own units.
        let own = w.v[j] / total / w.scale[j] / w.scale[j];
        if w.low[j] == w.high[j] || own < f64::MIN_POSITIVE {
            w.v[j] = f64::NAN;
        }
    }
}

/// Fills the lower triangle of `w.h` with `H`, `w.z` with `B' diag(count) (y - mean)` and
/// `w.colsum` with the column sums of `diag(count) B`.
fn weighted_gram(b: &[f64], y: &[f64], g: &Hdmr, w: &mut Fitter) {
    w.h.fill(0.0);
    w.z.fill(0.0);
    w.colsum.fill(0.0);
    let (q, m) = (g.q, g.m);
    let mut i = 0usize;
    while i < g.n {
        let mut k = 0usize;
        while i < g.n && k < HDMR_ROWS {
            // A row that was not drawn must not enter, not even as 0 * NaN.
            if w.count[i] > 0.0 {
                let s = w.count[i].sqrt();
                let from = &b[i * q..(i + 1) * q];
                for j in 0..g.d {
                    for f in 0..g.m1 {
                        w.a[k * q + j * g.m1 + f] = s * from[f * g.d + j];
                    }
                }
                for idx in 0..g.q - g.p {
                    w.a[k * q + g.p + idx] = s * from[g.p + idx];
                }
                for j in 0..q {
                    w.colsum[j] += s * w.a[k * q + j];
                }
                for j in 0..m {
                    w.b[k * m + j] = s * (y[i * m + j] * w.scale[j] - w.mean[j]);
                }
                k += 1;
            }
            i += 1;
        }
        if k == 0 {
            continue;
        }
        gram(TRANS, q, k, 1.0, &w.a, q, 1.0, &mut w.h, q);
        multiply(
            TRANS, NO_TRANS, q, m, k, 1.0, &w.a, q, &w.b, m, 1.0, &mut w.z, m,
        );
    }
}

/// `b = (l l')^-1 b` for the lower triangular `l`. The blocks are too small for a library call.
fn solve_small(l: &[f64], b: &mut [f64]) {
    let p = b.len();
    for i in 0..p {
        let mut t = b[i];
        for j in 0..i {
            t -= l[i * p + j] * b[j];
        }
        b[i] = t / l[i * p + i];
    }
    for s in 0..p {
        let i = p - 1 - s;
        let mut t = b[i];
        for j in i + 1..p {
            t -= l[j * p + i] * b[j];
        }
        b[i] = t / l[i * p + i];
    }
}

/// Fits the inputs in turn to what the others leave, one output at a time, until no input's squared
/// coefficients move by more than 1e-3 of the largest. Fills `w.c1`, `(p, m)`.
fn backfit(g: &Hdmr, w: &mut Fitter) -> bool {
    let (p, m1) = (g.p, g.m1);
    for i in 0..p {
        for j in 0..i + 1 {
            let v = w.h[i * g.q + j];
            w.g1[i * p + j] = v;
            w.g1[j * p + i] = v;
        }
    }
    let mm = m1 * m1;
    for j in 0..g.d {
        let mut trace = 0.0;
        for f in 0..m1 {
            trace += w.g1[(j * m1 + f) * (p + 1)];
        }
        for f in 0..m1 {
            for e in 0..m1 {
                w.factor[j * mm + f * m1 + e] = w.g1[(j * m1 + f) * p + j * m1 + e];
            }
            w.factor[j * mm + f * m1 + f] += g.ridge * trace / m1 as f64;
        }
        if !cholesky(&mut w.factor[j * mm..(j + 1) * mm], m1) {
            return false;
        }
    }
    for o in 0..g.m {
        // `w.r` is always `b - G1 c`.
        for i in 0..p {
            w.r[i] = w.z[i * g.m + o];
            w.c[i] = w.r[i];
        }
        for j in 0..g.d {
            solve_small(
                &w.factor[j * mm..(j + 1) * mm],
                &mut w.c[j * m1..(j + 1) * m1],
            );
        }
        for i in 0..p {
            take(&w.g1[i * p..(i + 1) * p], w.c[i], &mut w.r);
        }
        for j in 0..g.d {
            w.energy[j] = sum_squares(&w.c[j * m1..(j + 1) * m1], 0.0);
        }
        for _sweep in 0..g.sweeps {
            let mut moved = 0.0f64;
            let mut largest = 0.0f64;
            for j in 0..g.d {
                let at = j * m1;
                for f in 0..m1 {
                    let mut t = w.r[at + f];
                    for e in 0..m1 {
                        t += w.g1[(at + f) * p + at + e] * w.c[at + e];
                    }
                    w.step[f] = t;
                }
                solve_small(&w.factor[j * mm..(j + 1) * mm], &mut w.step);
                for f in 0..m1 {
                    take(
                        &w.g1[(at + f) * p..(at + f + 1) * p],
                        w.step[f] - w.c[at + f],
                        &mut w.r,
                    );
                    w.c[at + f] = w.step[f];
                }
                let own = sum_squares(&w.step, 0.0);
                moved = moved.max_nan((own - w.energy[j]).abs());
                largest = largest.max_nan(own);
                w.energy[j] = own;
            }
            if !matches!(
                moved.partial_cmp(&(1e-3 * largest)),
                Some(std::cmp::Ordering::Greater)
            ) {
                break;
            }
        }
        for i in 0..p {
            w.c1[i * g.m + o] = w.c[i];
        }
    }
    true
}

/// Fills `w.at` with `A' = G21 G1^+` and the lower triangle of `w.gt` with
/// `G22 - G21 G1^+ G12`, for the pseudo-inverse without the eigenvalues up to `ROOT_EPS` of the
/// largest.
fn project(g: &Hdmr, w: &mut Fitter) -> bool {
    let (p, k) = (g.p, g.k);
    w.vectors.copy_from_slice(&w.g1);
    if !eigen(&mut w.vectors, p, &mut w.values, &mut w.work) {
        return false;
    }
    let cut = ROOT_EPS * w.values[p - 1];
    for i in 0..p {
        let s = if w.values[i] > cut {
            1.0 / w.values[i].sqrt()
        } else {
            0.0
        };
        for j in 0..p {
            w.vectors[i * p + j] *= s;
        }
    }
    // E = G21 V' with the scaled vectors, so that G21 G1^+ G12 = E E'.
    multiply(
        NO_TRANS,
        TRANS,
        k,
        p,
        p,
        1.0,
        &w.h[p * g.q..],
        g.q,
        &w.vectors,
        p,
        0.0,
        &mut w.e,
        p,
    );
    multiply(
        NO_TRANS, NO_TRANS, k, p, p, 1.0, &w.e, p, &w.vectors, p, 0.0, &mut w.at, p,
    );
    for i in 0..k {
        let from = (p + i) * g.q + p;
        w.gt[i * k..i * k + i + 1].copy_from_slice(&w.h[from..from + i + 1]);
    }
    gram(NO_TRANS, k, p, -1.0, &w.e, p, 1.0, &mut w.gt, k);
    true
}

/// Fills `w.r1`, `(p, m)`, with `z1 - G1 c1`, the first-order moments of what the first order
/// leaves.
fn take_first_order(g: &Hdmr, w: &mut Fitter) {
    let pm = g.p * g.m;
    w.r1[..pm].copy_from_slice(&w.z[..pm]);
    multiply(
        NO_TRANS, NO_TRANS, g.p, g.m, g.p, -1.0, &w.g1, g.p, &w.c1, g.m, 1.0, &mut w.r1, g.m,
    );
}

/// Solves all pairs together into `w.x`, `(k, m)`. Keeps the projected block of every pair in
/// `w.blocks` and the right-hand side in `w.rhs`.
fn solve_pairs(g: &Hdmr, w: &mut Fitter) -> bool {
    let (p, k, m, m2) = (g.p, g.k, g.m, g.m2);
    let ridge = g.ridge.max_num(ROOT_EPS);
    let mut most = 0.0f64;
    let mut own = crate::alloc::filled(g.pairs, 0.0f64);
    for j in 0..g.pairs {
        let at = j * m2;
        let mut raw = 0.0f64;
        for f in 0..m2 {
            own[j] += w.gt[(at + f) * (k + 1)] / m2 as f64;
            raw += w.h[(p + at + f) * (g.q + 1)] / m2 as f64;
            for e in 0..f + 1 {
                let v = w.gt[(at + f) * k + at + e];
                w.blocks[(at + f) * m2 + e] = v;
                w.blocks[(at + e) * m2 + f] = v;
            }
        }
        w.lam[j] = (ridge * own[j]).max_num(ROOT_EPS * raw);
        most = most.max_num(own[j]);
    }

    // x = z2 - G21 c1 - A' (z1 - G1 c1)
    let km = k * m;
    w.x.copy_from_slice(&w.z[p * m..p * m + km]);
    multiply(
        NO_TRANS,
        NO_TRANS,
        k,
        m,
        p,
        -1.0,
        &w.h[p * g.q..],
        g.q,
        &w.c1,
        m,
        1.0,
        &mut w.x,
        m,
    );
    multiply(
        NO_TRANS, NO_TRANS, k, m, p, -1.0, &w.at, p, &w.r1, m, 1.0, &mut w.x, m,
    );
    w.rhs.copy_from_slice(&w.x);

    for j in 0..g.pairs {
        let live = own[j] > ROOT_EPS * most;
        for i in j * m2..(j + 1) * m2 {
            if live {
                w.gt[i * (k + 1)] += w.lam[j];
            } else {
                // A pair without variance beyond the first order gets zero coefficients.
                for l in 0..i {
                    w.gt[i * k + l] = 0.0;
                }
                for l in i + 1..k {
                    w.gt[l * k + i] = 0.0;
                }
                w.gt[i * (k + 1)] = 1.0;
                for o in 0..g.m {
                    w.x[i * g.m + o] = 0.0;
                }
            }
        }
    }
    if !cholesky(&mut w.gt, k) {
        return false;
    }
    solve(LOWER, NO_TRANS, &w.gt, k, &mut w.x, g.m);
    solve(LOWER, TRANS, &w.gt, k, &mut w.x, g.m);
    true
}

/// `to[o] += sum over i of a[i, o] b[i, o]` for two `(rows, m)` matrices.
fn add_dots(a: &[f64], b: &[f64], to: &mut [f64]) {
    let m = to.len();
    for i in 0..a.len() / m {
        let (x, y) = (&a[i * m..(i + 1) * m], &b[i * m..(i + 1) * m]);
        for o in 0..m {
            to[o] += x[o] * y[o];
        }
    }
}

/// Subtracts `n` times the squared mean of a term, whose values sum to `sums' c`, from `to`.
fn drop_mean(sums: &[f64], c: &[f64], n: f64, mean: &mut [f64], to: &mut [f64]) {
    let m = to.len();
    mean.fill(0.0);
    for i in 0..sums.len() {
        take(&c[i * m..(i + 1) * m], -sums[i], mean);
    }
    for o in 0..m {
        to[o] -= mean[o] * mean[o] / n;
    }
}

/// Writes `Sa` and `S`, each `(m, d + pairs)`. A term's coefficients in `B` are its own, and for a
/// pair also `-A c` on the first-order columns.
fn write_ancova(g: &Hdmr, w: &mut Fitter, out: &mut [f64]) {
    let (p, k, m, m1, m2) = (g.p, g.k, g.m, g.m1, g.m2);
    let n = g.n as f64;
    let terms = g.d + g.pairs;
    let pm = p * m;
    w.total[..pm].copy_from_slice(&w.c1);
    w.total[pm..pm + k * m].copy_from_slice(&w.x);
    if k > 0 {
        multiply(
            TRANS,
            NO_TRANS,
            p,
            m,
            k,
            -1.0,
            &w.at,
            p,
            &w.x,
            m,
            1.0,
            &mut w.total,
            m,
        );
    }
    // ht = B' W (y0 - mean(y0)), with y0 the sum of all terms.
    symmetric_product(&w.h, g.q, &w.total, m, &mut w.ht);
    let mut mean = crate::alloc::filled(m, 0.0f64);
    for i in 0..g.q {
        take(&w.total[i * m..(i + 1) * m], -w.colsum[i] / n, &mut mean);
    }
    for i in 0..g.q {
        take(&mean, w.colsum[i], &mut w.ht[i * m..(i + 1) * m]);
    }
    // The rows of a pair in ht, less its first-order part: ht2 - A' ht1. The same for the column
    // sums.
    let mut pair_h = crate::alloc::filled(k * m, 0.0f64);
    let mut sums = crate::alloc::filled(k, 0.0f64);
    if k > 0 {
        pair_h.copy_from_slice(&w.ht[pm..pm + k * m]);
        multiply(
            NO_TRANS,
            NO_TRANS,
            k,
            m,
            p,
            -1.0,
            &w.at,
            p,
            &w.ht,
            m,
            1.0,
            &mut pair_h,
            m,
        );
        sums.copy_from_slice(&w.colsum[p..p + k]);
        multiply(
            NO_TRANS, NO_TRANS, k, 1, p, -1.0, &w.at, p, &w.colsum, 1, 1.0, &mut sums, 1,
        );
    }

    let mut own = crate::alloc::filled(m, 0.0f64);
    let mut all = crate::alloc::filled(m, 0.0f64);
    let mut bx = crate::alloc::filled(m2 * m, 0.0f64);
    for t in 0..terms {
        own.fill(0.0);
        all.fill(0.0);
        if t < g.d {
            let c = &w.c1[t * m1 * m..(t + 1) * m1 * m];
            multiply(
                NO_TRANS,
                NO_TRANS,
                m1,
                m,
                m1,
                1.0,
                &w.g1[t * m1 * (p + 1)..],
                p,
                c,
                m,
                0.0,
                &mut bx,
                m,
            );
            add_dots(c, &bx, &mut own);
            add_dots(c, &w.ht[t * m1 * m..(t + 1) * m1 * m], &mut all);
            drop_mean(&w.colsum[t * m1..(t + 1) * m1], c, n, &mut mean, &mut own);
        } else {
            let j = t - g.d;
            let c = &w.x[j * m2 * m..(j + 1) * m2 * m];
            multiply(
                NO_TRANS,
                NO_TRANS,
                m2,
                m,
                m2,
                1.0,
                &w.blocks[j * m2 * m2..(j + 1) * m2 * m2],
                m2,
                c,
                m,
                0.0,
                &mut bx,
                m,
            );
            add_dots(c, &bx, &mut own);
            add_dots(c, &pair_h[j * m2 * m..(j + 1) * m2 * m], &mut all);
            drop_mean(&sums[j * m2..(j + 1) * m2], c, n, &mut mean, &mut own);
        }
        for o in 0..m {
            out[o * terms + t] = own[o].max_nan(0.0) / w.v[o];
            out[(m + o) * terms + t] = all[o] / w.v[o];
        }
    }
}

/// The sizes of a fit whose bases have `len` values: without room for the pairs, it has order 1.
fn hdmr_sizes(
    len: usize,
    n: usize,
    m: usize,
    d: usize,
    m1: usize,
    sweeps: usize,
    ridge: f64,
) -> Hdmr {
    let (p, m2) = (d * m1, m1 * m1);
    let pairs = if len == n * p { 0 } else { d * (d - 1) / 2 };
    let k = pairs * m2;
    Hdmr {
        n,
        d,
        m1,
        m2,
        p,
        k,
        q: p + k,
        pairs,
        m,
        sweeps,
        ridge,
    }
}

/// Fits the expansion to one sample of `rows`. `out` gets `Sa` and `S`.
fn fit_sample(
    b: &[f64],
    y: &[f64],
    rows: &[i32],
    g: &Hdmr,
    w: &mut Fitter,
    out: &mut [f64],
) -> bool {
    output_moments(y, rows, g, w);
    weighted_gram(b, y, g, w);
    if !backfit(g, w) {
        return false;
    }
    take_first_order(g, w);
    if g.pairs > 0 && !(project(g, w) && solve_pairs(g, w)) {
        return false;
    }
    write_ancova(g, w, out);
    true
}

/// One resample. `out` gets `Sa`, `S` and 1, or NaN and 0 when a factorization failed.
fn refit_hdmr(b: &[f64], y: &[f64], rows: &[i32], g: &Hdmr, w: &mut Fitter, out: &mut [f64]) {
    let last = out.len() - 1;
    out.fill(f64::NAN);
    out[last] = if fit_sample(b, y, rows, g, w, &mut out[..last]) {
        1.0
    } else {
        0.0
    };
}

/// Refits every resample. Returns 0, or 1 when a size does not match.
#[allow(clippy::too_many_arguments)]
pub fn hdmr(
    y: &[f64],
    b: &[f64],
    rows: &[i32],
    n: usize,
    m: usize,
    d: usize,
    m1: usize,
    sweeps: usize,
    ridge: f64,
    out: &mut [f64],
) -> i32 {
    if n == 0 || m == 0 || d == 0 || m1 == 0 || rows.is_empty() || !rows.len().is_multiple_of(n) {
        return 1;
    }
    let g = hdmr_sizes(b.len(), n, m, d, m1, sweeps, ridge);
    let len = 2 * m * (d + g.pairs) + 1;
    if b.len() != n * g.q || y.len() != n * m || out.len() != rows.len() / n * len {
        return 1;
    }
    // A few resamples per task reuse one set of buffers.
    let per = (rows.len() / n / 64).clamp(1, 16);
    par::for_each_chunk(out, per * len, |t, part| {
        let mut w = fitter(&g);
        for i in 0..part.len() / len {
            let r = t * per + i;
            refit_hdmr(
                b,
                y,
                &rows[r * n..(r + 1) * n],
                &g,
                &mut w,
                &mut part[i * len..(i + 1) * len],
            );
        }
    });
    0
}

/// The cubic B-spline over the knots 0 to 4.
fn cubic(u: f64) -> f64 {
    if !(0.0..=4.0).contains(&u) {
        0.0
    } else if u < 1.0 {
        u * u * u / 6.0
    } else if u < 2.0 {
        (-3.0 * (u * u * u) + 12.0 * (u * u) - 12.0 * u + 4.0) / 6.0
    } else if u < 3.0 {
        (3.0 * (u * u * u) - 24.0 * (u * u) + 60.0 * u - 44.0) / 6.0
    } else {
        (4.0 - u) * (4.0 - u) * (4.0 - u) / 6.0
    }
}

/// Fills `b` with the bases of the rows of `x`, `(n, d)`, for `intervals` B-spline intervals.
pub fn hdmr_basis(x: &[f64], n: usize, d: usize, intervals: usize, b: &mut [f64]) -> i32 {
    let m1 = intervals + 3;
    let (p, m2) = (m1 * d, m1 * m1);
    if n == 0 || d == 0 || intervals == 0 || x.len() != n * d || !b.len().is_multiple_of(n) {
        return 1;
    }
    let q = b.len() / n;
    if q != p && q != p + m2 * (d * (d - 1) / 2) {
        return 1;
    }
    let m = intervals as f64;
    let step = (16384 / q).max(1);
    par::for_each_chunk(b, step * q, |t, part| {
        for i in 0..part.len() / q {
            let row = t * step + i;
            for j in 0..d {
                let v = x[row * d + j];
                for f in 0..m1 {
                    let s = cubic(v * m - f as f64 + 3.0) * (m * m * m);
                    // A non-finite input must give NaN, not an empty support.
                    let kept = if s > 0.0 { s } else { 0.0 };
                    part[i * q + f * d + j] = if v.is_finite() { kept } else { f64::NAN };
                }
            }
            if q > p {
                let mut at = i * q + p;
                for j in 0..d {
                    for l in j + 1..d {
                        for f in 0..m1 {
                            let left = part[i * q + f * d + j];
                            for e in 0..m1 {
                                part[at + f * m1 + e] = left * part[i * q + e * d + l];
                            }
                        }
                        at += m2;
                    }
                }
            }
        }
    });
    0
}

/// Adds to `out` the variance that the ridge takes from the fit of one term, for each output.
#[allow(clippy::too_many_arguments)]
fn ridge_loss(
    block: &[f64],
    moments: &[f64],
    q: usize,
    ridge: f64,
    floor: f64,
    noise: &[f64],
    out: &mut [f64],
) -> bool {
    let m = out.len();
    let mut vectors = crate::alloc::copied(block);
    let mut values = crate::alloc::filled(q, 0.0f64);
    let mut work = crate::alloc::filled(34 * q, 0.0f64);
    let mut scale = 0.0f64;
    for i in 0..q {
        scale += block[i * (q + 1)] / q as f64;
    }
    if !eigen(&mut vectors, q, &mut values, &mut work) {
        return false;
    }
    let mut first = 0.0f64;
    let mut second = 0.0f64;
    let mut along = crate::alloc::filled(m, 0.0f64);
    for i in 0..q {
        if !matches!(
            values[i].partial_cmp(&floor),
            Some(std::cmp::Ordering::Greater)
        ) {
            continue;
        }
        let kept = values[i] / (values[i] + ridge * scale);
        let share = 1.0 - kept * kept;
        first += share;
        second += share * share;
        along.fill(0.0);
        for j in 0..q {
            take(
                &moments[j * m..(j + 1) * m],
                -vectors[i * q + j],
                &mut along,
            );
        }
        for o in 0..m {
            out[o] += along[o] * along[o] / values[i] * share;
        }
    }
    let limit = first + 3.0 * (2.0 * second).sqrt();
    for o in 0..m {
        out[o] -= noise[o] * limit;
    }
    true
}

/// Fills `out`, `(m, terms)`, with the share of the variance that the ridge takes from each term.
fn ridge_losses(g: &Hdmr, w: &Fitter, out: &mut [f64]) -> bool {
    let (p, m, m1, m2) = (g.p, g.m, g.m1, g.m2);
    let terms = g.d + g.pairs;
    // What the first-order fit leaves: |y|^2 - 2 c' z + c' G c = |y|^2 - c' (z + r).
    let mut noise = crate::alloc::copied(&w.v);
    for i in 0..p {
        for (o, value) in noise.iter_mut().enumerate() {
            *value -= w.c1[i * m + o] * (w.z[i * m + o] + w.r1[i * m + o]);
        }
    }
    let free = g.n as f64 - (g.d * (m1 - 1)) as f64;
    for value in noise.iter_mut() {
        *value = value.max_nan(0.0) / free.max_num(1.0);
    }
    for t in 0..terms {
        let mut lost = crate::alloc::filled(m, 0.0f64);
        if t < g.d {
            let mut block = crate::alloc::filled(m1 * m1, 0.0f64);
            let mut trace = 0.0f64;
            for f in 0..m1 {
                let from = (t * m1 + f) * p + t * m1;
                block[f * m1..(f + 1) * m1].copy_from_slice(&w.g1[from..from + m1]);
                trace += block[f * (m1 + 1)];
            }
            let mut own = crate::alloc::copied(&w.r1[t * m1 * m..(t + 1) * m1 * m]);
            multiply(
                NO_TRANS,
                NO_TRANS,
                m1,
                m,
                m1,
                1.0,
                &block,
                m1,
                &w.c1[t * m1 * m..(t + 1) * m1 * m],
                m,
                1.0,
                &mut own,
                m,
            );
            let floor = 100.0 * f64::EPSILON * trace / m1 as f64;
            if !ridge_loss(&block, &own, m1, g.ridge, floor, &noise, &mut lost) {
                return false;
            }
        } else {
            let j = t - g.d;
            let mut raw = 0.0f64;
            for f in 0..m2 {
                raw += w.h[(p + j * m2 + f) * (g.q + 1)] / m2 as f64;
            }
            let block = &w.blocks[j * m2 * m2..(j + 1) * m2 * m2];
            let own = &w.rhs[j * m2 * m..(j + 1) * m2 * m];
            if !ridge_loss(block, own, m2, g.ridge, ROOT_EPS * raw, &noise, &mut lost) {
                return false;
            }
        }
        for o in 0..m {
            out[o * terms + t] = lost[o] / w.v[o];
        }
    }
    true
}

/// Fills `out`, `(m, terms)`, with the fall of the sum of squares that each term brings on its own,
/// after the terms of the lower order.
fn term_gains(g: &Hdmr, w: &mut Fitter, out: &mut [f64]) {
    let (p, m, m1, m2) = (g.p, g.m, g.m1, g.m2);
    let terms = g.d + g.pairs;
    let mut cross = crate::alloc::filled(m, 0.0f64);
    let mut own = crate::alloc::filled(m, 0.0f64);
    let mut bx = crate::alloc::filled(m2 * m, 0.0f64);
    for t in 0..terms {
        cross.fill(0.0);
        own.fill(0.0);
        let first = t < g.d;
        let size = if first { m1 } else { m2 };
        let at = (if first { t } else { t - g.d }) * size;
        if first {
            let c = &w.c1[at * m..(at + size) * m];
            let z = &w.z[at * m..(at + size) * m];
            multiply(
                NO_TRANS,
                NO_TRANS,
                size,
                m,
                size,
                1.0,
                &w.g1[at * (p + 1)..],
                p,
                c,
                m,
                0.0,
                &mut bx,
                m,
            );
            add_dots(c, z, &mut cross);
            add_dots(c, &bx, &mut own);
        } else {
            let c = &w.x[at * m..(at + size) * m];
            let z = &w.rhs[at * m..(at + size) * m];
            multiply(
                NO_TRANS,
                NO_TRANS,
                size,
                m,
                size,
                1.0,
                &w.blocks[at * size..],
                size,
                c,
                m,
                0.0,
                &mut bx,
                m,
            );
            add_dots(c, z, &mut cross);
            add_dots(c, &bx, &mut own);
        }
        for o in 0..m {
            out[o * terms + t] = 2.0 * cross[o] - own[o];
        }
    }
}

/// Copies the first-order coefficients `c`, one input after the other, to the column order of the
/// bases.
fn by_function(c: &[f64], g: &Hdmr, to: &mut [f64]) {
    let (d, m, m1) = (g.d, g.m, g.m1);
    for j in 0..d {
        for f in 0..m1 {
            let from = (j * m1 + f) * m;
            let dest = (f * d + j) * m;
            to[dest..dest + m].copy_from_slice(&c[from..from + m]);
        }
    }
}

/// Fills `sums`, `(3, m)`, with the sums of squares of the scaled outputs about their means, of
/// what the first-order terms leave and of what all terms leave.
fn sums_of_squares(b: &[f64], y: &[f64], c: &[f64], g: &Hdmr, w: &mut Fitter, sums: &mut [f64]) {
    let (n, m, p, q) = (g.n, g.m, g.p, g.q);
    let mut c1 = crate::alloc::filled(p * m, 0.0f64);
    by_function(&w.c1, g, &mut c1);
    let mut left = crate::alloc::filled(HDMR_ROWS * m, 0.0f64);
    sums.fill(0.0);
    let mut i = 0usize;
    while i < n {
        let rows = HDMR_ROWS.min(n - i);
        for k in 0..rows {
            for o in 0..m {
                w.b[k * m + o] = y[(i + k) * m + o] * w.scale[o] - w.mean[o];
            }
        }
        left[..rows * m].copy_from_slice(&w.b[..rows * m]);
        multiply(
            NO_TRANS,
            NO_TRANS,
            rows,
            m,
            p,
            -1.0,
            &b[i * q..],
            q,
            &c1,
            m,
            1.0,
            &mut left[..rows * m],
            m,
        );
        for k in 0..rows * m {
            sums[k % m] += w.b[k] * w.b[k];
            sums[m + k % m] += left[k] * left[k];
        }
        multiply(
            NO_TRANS,
            NO_TRANS,
            rows,
            m,
            q,
            -1.0,
            &b[i * q..],
            q,
            c,
            m,
            1.0,
            &mut w.b[..rows * m],
            m,
        );
        for k in 0..rows * m {
            sums[2 * m + k % m] += w.b[k] * w.b[k];
        }
        i += rows;
    }
}

/// Fits the expansion with the bases `b`, `(n, q)`, to the outputs `y`, `(n, m)`.
#[allow(clippy::too_many_arguments)]
pub fn hdmr_fit(
    y: &[f64],
    b: &[f64],
    n: usize,
    m: usize,
    d: usize,
    m1: usize,
    sweeps: usize,
    ridge: f64,
    losses: bool,
    c: &mut [f64],
    out: &mut [f64],
) -> i32 {
    if n == 0 || m == 0 || d == 0 || m1 == 0 || !b.len().is_multiple_of(n) {
        return 1;
    }
    let g = hdmr_sizes(b.len(), n, m, d, m1, sweeps, ridge);
    let (p, terms) = (g.p, d + g.pairs);
    if b.len() != n * g.q
        || y.len() != n * m
        || c.len() != g.q * m
        || out.len() != 4 * m * terms + 5 * m
    {
        return 1;
    }
    let rows = crate::alloc::i32_indexes(n);
    let mut w = fitter(&g);
    if !fit_sample(b, y, &rows, &g, &mut w, &mut out[..2 * m * terms]) {
        return 2;
    }
    let pm = p * m;
    by_function(&w.total, &g, &mut c[..pm]);
    c[pm..].copy_from_slice(&w.total[pm..]);
    term_gains(&g, &mut w, &mut out[2 * m * terms..3 * m * terms]);
    out[3 * m * terms..4 * m * terms].fill(0.0);
    if losses && !ridge_losses(&g, &w, &mut out[3 * m * terms..4 * m * terms]) {
        return 2;
    }
    let at = 4 * m * terms;
    sums_of_squares(b, y, c, &g, &mut w, &mut out[at + m..at + 4 * m]);
    for o in 0..m {
        out[at + o] = w.mean[o] / w.scale[o];
        out[at + 4 * m + o] = w.scale[o];
    }
    for i in 0..g.q * m {
        c[i] /= w.scale[i % m];
    }
    0
}
