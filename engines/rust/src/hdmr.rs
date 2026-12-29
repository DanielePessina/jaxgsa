//! HDMR refits of order 1 and 2 on row resamples, the ANCOVA indices of each refit, and the fit
//! on the full sample with its bases.

use crate::blas::{
    cholesky, eigen, gram, multiply, solve, symmetric_product, LOWER, NO_TRANS, TRANS,
};
use crate::par;
use crate::real::Real;
use crate::vector::Vector;

/// Rows per matrix product.
const HDMR_ROWS: usize = 512;
/// Outputs that the backfit takes at a time.
const LANES: usize = 8;
/// `sqrt(f64.EPSILON)`: jaxgsa's cut for eigenvalues, dead pairs and the least pair ridge.
const ROOT_EPS: f64 = 1.4901161193847656e-8;

/// `n` rows, `d` inputs, `m1` functions per input, `r` per input of a pair, `m2 = r * r` per pair,
/// `p` first-order columns, `pairs` pairs with `k` columns, and `m` outputs.
#[derive(Clone, Copy)]
struct Hdmr {
    n: usize,
    d: usize,
    m1: usize,
    r: usize,
    m2: usize,
    p: usize,
    k: usize,
    pairs: usize,
    m: usize,
    sweeps: usize,
    ridge: f64,
}

impl Hdmr {
    /// The sizes for pairs of `r` functions per input.
    fn with(self, r: usize) -> Hdmr {
        let m2 = r * r;
        let k = self.pairs * m2;
        Hdmr { r, m2, k, ..self }
    }
}

/// The first-order bases of all rows, one input after the other.
///
/// The `m1` splines of an input add up to a constant. The product of the constant and a spline is a
/// first-order function, so the fit gives it no part of a pair. `turn`, `(m1 - 1, m1)`, has
/// orthonormal rows that add up to 0: the functions `turned = turn * splines` leave the constant
/// out. Their products are all that a pair needs, and as the rows are orthonormal, the coefficients
/// keep their length and the ridge its effect.
struct Bases {
    splines: Vec<f64>,
    turned: Vec<f64>,
    turn: Vec<f64>,
    /// Whether the splines of every row add up to the constant, as they do in the bounds.
    whole: bool,
}

fn split_bases(b: &[f64], n: usize, d: usize, m1: usize, pairs: bool) -> Bases {
    let (p, r) = (d * m1, m1 - 1);
    let mut splines = crate::alloc::filled(n * p, 0.0);
    for (from, to) in b.chunks_exact(b.len() / n).zip(splines.chunks_exact_mut(p)) {
        for j in 0..d {
            for f in 0..m1 {
                to[j * m1 + f] = from[f * d + j];
            }
        }
    }
    if !pairs {
        return Bases {
            splines,
            turned: Vec::new(),
            turn: Vec::new(),
            whole: true,
        };
    }
    let mut turn = crate::alloc::filled(r * m1, 0.0f64);
    for f in 0..r {
        let size = (f + 1) as f64;
        let scale = (size * (size + 1.0)).sqrt();
        turn[f * m1..f * m1 + f + 1].fill(1.0 / scale);
        turn[f * m1 + f + 1] = -size / scale;
    }
    let mut turned = crate::alloc::filled(n * d * r, 0.0);
    multiply(
        NO_TRANS,
        TRANS,
        n * d,
        r,
        m1,
        1.0,
        &splines,
        m1,
        &turn,
        m1,
        0.0,
        &mut turned,
        r,
    );
    let sum = ((m1 - 3) as f64).powi(3);
    // A NaN counts as inside. It makes every fit that draws it NaN.
    let whole = !splines
        .chunks_exact(m1)
        .any(|x| (x.iter().sum::<f64>() - sum).abs() > 1e-9 * sum);
    Bases {
        splines,
        turned,
        turn,
        whole,
    }
}

/// Buffers of one task.
struct Fitter {
    drawn: Vec<(usize, f64)>,
    count: Vec<f64>,
    right: Vec<f64>,
    side: Vec<f64>,
    colsum: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
    scale: Vec<f64>,
    mean: Vec<f64>,
    shift: Vec<f64>,
    v: Vec<f64>,
    z: Vec<f64>,
    g1: Vec<f64>,
    factor: Vec<f64>,
    c1: Vec<f64>,
    r1: Vec<f64>,
    vectors: Vec<f64>,
    values: Vec<f64>,
    work: Vec<f64>,
    total: Vec<f64>,
    ht: Vec<f64>,
    pair: Pairs,
}

/// The buffers for the pairs.
struct Pairs {
    products: Vec<f64>,
    side: Vec<f64>,
    colsum: Vec<f64>,
    z: Vec<f64>,
    g21: Vec<f64>,
    g22: Vec<f64>,
    raw: Vec<f64>,
    e: Vec<f64>,
    at: Vec<f64>,
    blocks: Vec<f64>,
    lam: Vec<f64>,
    x: Vec<f64>,
    rhs: Vec<f64>,
}

fn fitter(g: &Hdmr) -> Fitter {
    Fitter {
        drawn: crate::alloc::filled(g.n, (0, 0.0)),
        count: crate::alloc::filled(g.n, 0.0),
        right: crate::alloc::filled(HDMR_ROWS * (g.p + g.m + 1), 0.0),
        side: crate::alloc::filled(g.p * (g.m + 1), 0.0),
        colsum: crate::alloc::filled(g.p, 0.0),
        low: crate::alloc::filled(g.m, 0.0),
        high: crate::alloc::filled(g.m, 0.0),
        scale: crate::alloc::filled(g.m, 0.0),
        mean: crate::alloc::filled(g.m, 0.0),
        shift: crate::alloc::filled(g.m, 0.0),
        v: crate::alloc::filled(g.m, 0.0),
        z: crate::alloc::filled(g.p * g.m, 0.0),
        g1: crate::alloc::filled(g.p * g.p, 0.0),
        factor: crate::alloc::filled(g.d * g.m1 * g.m1, 0.0),
        c1: crate::alloc::filled(g.p * g.m, 0.0),
        r1: crate::alloc::filled(g.p * g.m, 0.0),
        vectors: crate::alloc::filled(g.p * g.p, 0.0),
        values: crate::alloc::filled(g.p, 0.0),
        work: crate::alloc::filled(34 * g.p, 0.0),
        total: crate::alloc::filled(g.p * g.m, 0.0),
        ht: crate::alloc::filled(g.p * g.m, 0.0),
        pair: pair_buffers(g),
    }
}

fn pair_buffers(g: &Hdmr) -> Pairs {
    Pairs {
        products: crate::alloc::filled(HDMR_ROWS * g.k, 0.0),
        side: crate::alloc::filled(g.k * (g.p + g.m + 1), 0.0),
        colsum: crate::alloc::filled(g.k, 0.0),
        z: crate::alloc::filled(g.k * g.m, 0.0),
        g21: crate::alloc::filled(g.k * g.p, 0.0),
        g22: crate::alloc::filled(g.k * g.k, 0.0),
        raw: crate::alloc::filled(g.pairs, 0.0),
        e: crate::alloc::filled(g.k * g.p, 0.0),
        at: crate::alloc::filled(g.k * g.p, 0.0),
        blocks: crate::alloc::filled(g.k * g.m2, 0.0),
        lam: crate::alloc::filled(g.pairs, 0.0),
        x: crate::alloc::filled(g.k * g.m, 0.0),
        rhs: crate::alloc::filled(g.k * g.m, 0.0),
    }
}

/// `to -= by * from`.
#[inline]
fn take(from: &[f64], by: f64, to: &mut [f64]) {
    for i in 0..to.len() {
        to[i] -= by * from[i];
    }
}

/// Lists the drawn rows with their counts, and fills `w.scale` and a first `w.mean`.
fn output_ranges(y: &[f64], rows: &[i32], g: &Hdmr, w: &mut Fitter) {
    let (n, m) = (g.n as f64, g.m);
    w.count.fill(0.0);
    for &r in rows {
        w.count[r as usize] += 1.0;
    }
    // A row that was not drawn must not enter, not even as 0 * NaN.
    w.drawn.resize(g.n, (0, 0.0));
    let mut many = 0;
    for (i, count) in w.count.iter().enumerate() {
        w.drawn[many] = (i, *count);
        many += usize::from(*count > 0.0);
    }
    w.drawn.truncate(many);
    w.low.fill(f64::INFINITY);
    w.high.fill(f64::NEG_INFINITY);
    w.mean.fill(0.0);
    for &(i, count) in &w.drawn {
        let part = count / n;
        let own = &y[i * m..(i + 1) * m];
        for ((v, low), (high, mean)) in own
            .iter()
            .zip(&mut w.low)
            .zip(w.high.iter_mut().zip(&mut w.mean))
        {
            *low = low.min_nan(*v);
            *high = high.max_nan(*v);
            *mean += part * v;
        }
    }
    for j in 0..m {
        let spread = w.high[j] - w.low[j];
        w.scale[j] = if spread > 0.0 && spread.is_finite() {
            2.0f64.powf((-spread.log2().floor() - 1.0).clamp(-1022.0, 1023.0))
        } else {
            1.0
        };
        // A constant output leaves exactly 0.
        if spread == 0.0 {
            w.mean[j] = w.low[j];
        }
        w.mean[j] *= w.scale[j];
    }
}

/// Fills the rows of `to` with the splines, the centred outputs and 1, times the root of the count.
fn weighted_rows(
    x: &Bases,
    y: &[f64],
    rows: &[(usize, f64)],
    (scale, mean): (&[f64], &[f64]),
    to: &mut [f64],
) {
    let m = scale.len();
    let width = to.len() / HDMR_ROWS;
    let p = width - m - 1;
    for (to, &(i, count)) in to.chunks_exact_mut(width).zip(rows) {
        let root = count.sqrt();
        let (first, rest) = to.split_at_mut(p);
        for (to, from) in first.iter_mut().zip(&x.splines[i * p..(i + 1) * p]) {
            *to = root * from;
        }
        let y = y[i * m..(i + 1) * m].iter().zip(scale).zip(mean);
        for (to, ((y, scale), mean)) in rest.iter_mut().zip(y) {
            *to = root * (y * scale - mean);
        }
        rest[m] = root;
    }
}

/// With `B1` the splines and `W` the counts of the rows, fills `w.g1` with `B1' W B1`, `w.z` with
/// `B1' W (y - mean)`, `w.colsum` with the column sums of `W B1`, and `w.v` with the sum of squares
/// of each output, and `w.shift` with the rounding error of `w.mean`, times `n`.
fn first_moments(x: &Bases, y: &[f64], g: &Hdmr, w: &mut Fitter) {
    let (p, m, n) = (g.p, g.m, g.n as f64);
    let width = p + m + 1;
    for to in [&mut w.g1, &mut w.side, &mut w.shift, &mut w.v] {
        to.fill(0.0);
    }
    for rows in w.drawn.chunks(HDMR_ROWS) {
        let (k, right) = (rows.len(), &mut w.right);
        weighted_rows(x, y, rows, (&w.scale, &w.mean), right);
        gram(TRANS, p, k, 1.0, right, width, 1.0, &mut w.g1, p);
        multiply(
            TRANS,
            NO_TRANS,
            p,
            m + 1,
            k,
            1.0,
            right,
            width,
            &right[p..],
            width,
            1.0,
            &mut w.side,
            m + 1,
        );
        for row in right.chunks_exact(width).take(k) {
            let root = row[p + m];
            for (e, (shift, v)) in row[p..].iter().zip(w.shift.iter_mut().zip(&mut w.v)) {
                *shift += root * e;
                *v += e * e;
            }
        }
    }
    for (i, row) in w.side.chunks_exact(m + 1).enumerate() {
        w.z[i * m..(i + 1) * m].copy_from_slice(&row[..m]);
        w.colsum[i] = row[m];
    }
    for i in 0..p {
        for j in 0..i {
            w.g1[j * p + i] = w.g1[i * p + j];
        }
        // `w.shift` is the rounding error of the mean, times `n`.
        take(&w.shift, w.colsum[i] / n, &mut w.z[i * m..(i + 1) * m]);
    }
    for j in 0..m {
        w.v[j] -= w.shift[j] * w.shift[j] / n;
        // jaxgsa also drops an output whose variance is no normal number in its own units.
        let own = w.v[j] / n / w.scale[j] / w.scale[j];
        if w.low[j] == w.high[j] || own < f64::MIN_POSITIVE {
            w.v[j] = f64::NAN;
        }
    }
}

/// Fills `to` with `s` times the products of the `r` functions of the inputs of each pair.
#[inline(always)]
fn pair_products(from: &[f64], s: f64, r: usize, to: &mut [f64]) {
    let mut at = 0;
    for j in 0..from.len() / r {
        let (own, others) = from[j * r..].split_at(r);
        for right in others.chunks_exact(r) {
            for left in own {
                let to = &mut to[at..at + r];
                for f in 0..r {
                    to[f] = s * left * right[f];
                }
                at += r;
            }
        }
    }
}

/// With `B2` the bases of the pairs, fills `w.pair.g21` with `B2' W B1`, the lower triangle of
/// `w.pair.g22` with `B2' W B2`, `w.pair.z` with `B2' W (y - mean)` and `w.pair.colsum` with the
/// column sums of `W B2`.
fn pair_moments(x: &Bases, y: &[f64], g: &Hdmr, w: &mut Fitter) {
    let (p, k, m) = (g.p, g.k, g.m);
    let (o, per_row) = (&mut w.pair, g.d * g.r);
    let width = p + m + 1;
    let bases = if g.r < g.m1 { &x.turned } else { &x.splines };
    o.g22.fill(0.0);
    o.side.fill(0.0);
    for rows in w.drawn.chunks(HDMR_ROWS) {
        let n = rows.len();
        weighted_rows(x, y, rows, (&w.scale, &w.mean), &mut w.right);
        for (t, &(i, count)) in rows.iter().enumerate() {
            let from = &bases[i * per_row..(i + 1) * per_row];
            let to = &mut o.products[t * k..(t + 1) * k];
            // The compiler writes faster code for a known size. These are those of 2 intervals.
            match g.r {
                4 => pair_products(from, count.sqrt(), 4, to),
                5 => pair_products(from, count.sqrt(), 5, to),
                r => pair_products(from, count.sqrt(), r, to),
            }
        }
        gram(TRANS, k, n, 1.0, &o.products, k, 1.0, &mut o.g22, k);
        multiply(
            TRANS,
            NO_TRANS,
            k,
            width,
            n,
            1.0,
            &o.products,
            k,
            &w.right,
            width,
            1.0,
            &mut o.side,
            width,
        );
    }
    for (i, row) in o.side.chunks_exact(width).enumerate() {
        o.g21[i * p..(i + 1) * p].copy_from_slice(&row[..p]);
        o.z[i * m..(i + 1) * m].copy_from_slice(&row[p..p + m]);
        o.colsum[i] = row[p + m];
        // The same mean as in the first order, not rounded once more.
        take(
            &w.shift,
            o.colsum[i] / g.n as f64,
            &mut o.z[i * m..(i + 1) * m],
        );
    }
    // The mean diagonal of each pair over its `m1 * m1` products of splines. Those with the constant
    // are not in `g22` if `r < m1`. The traces of the inputs give their part.
    let trace = |a: &[f64], size: usize, at: usize, len: usize| -> f64 {
        (at..at + len).map(|i| a[i * (size + 1)]).sum()
    };
    let mut t = 0;
    for j in 0..g.d {
        for l in j + 1..g.d {
            o.raw[t] = trace(&o.g22, k, t * g.m2, g.m2);
            if g.r < g.m1 {
                let (sum, n) = (((g.m1 - 3) as f64).powi(3), g.n as f64);
                let square = sum * sum / g.m1 as f64;
                let both = trace(&w.g1, p, j * g.m1, g.m1) + trace(&w.g1, p, l * g.m1, g.m1);
                o.raw[t] += square * (both - n * square);
            }
            o.raw[t] /= (g.m1 * g.m1) as f64;
            t += 1;
        }
    }
}

/// `b = (l l')^-1 b` for the lower triangular `l`. The blocks are too small for a library call.
#[inline(always)]
fn solve_small<const L: usize>(l: &[f64], b: &mut [[f64; L]]) {
    let p = b.len();
    for i in 0..p {
        let mut t = b[i];
        for j in 0..i {
            t = t.sub(b[j].mul([l[i * p + j]; L]));
        }
        b[i] = t.map(|v| v / l[i * p + i]);
    }
    for i in (0..p).rev() {
        let mut t = b[i];
        for j in i + 1..p {
            t = t.sub(b[j].mul([l[j * p + i]; L]));
        }
        b[i] = t.map(|v| v / l[i * p + i]);
    }
}

/// Fits the inputs in turn to what the others leave, for `L` outputs from `at` on. An output stops
/// when no input's squared coefficients move by more than 1e-3 of the largest.
fn sweep<const L: usize>(g: &Hdmr, w: &mut Fitter, at: usize) {
    let (p, m1, mm) = (g.p, g.m1, g.m1 * g.m1);
    let load = |i: usize| <[f64; L]>::load(&w.z[i * g.m + at..]);
    let mut c: Vec<[f64; L]> = (0..p).map(load).collect();
    // `r` is always `b - G1 c`.
    let mut r = c.clone();
    for (j, c) in c.chunks_exact_mut(m1).enumerate() {
        solve_small(&w.factor[j * mm..(j + 1) * mm], c);
    }
    let squares = |c: &[[f64; L]]| c.iter().fold([0.0; L], |t, v| t.add(v.mul(*v)));
    let mut energy: Vec<[f64; L]> = c.chunks_exact(m1).map(squares).collect();
    // `r -= G1 step` for the step of input `j`.
    let take_step = |r: &mut [[f64; L]], j: usize, step: &[[f64; L]]| {
        for (i, r) in r.iter_mut().enumerate() {
            for (g1, s) in w.g1[i * p + j * m1..].iter().zip(step) {
                *r = r.sub(s.mul([*g1; L]));
            }
        }
    };
    for (j, c) in c.chunks_exact(m1).enumerate() {
        take_step(&mut r, j, c);
    }
    let mut step = crate::alloc::filled(m1, [0.0; L]);
    let mut moves = [true; L];
    for _sweep in 0..g.sweeps {
        let mut moved = [0.0f64; L];
        let mut largest = [0.0f64; L];
        for j in 0..g.d {
            let own = j * m1..(j + 1) * m1;
            for (f, step) in step.iter_mut().enumerate() {
                *step = r[j * m1 + f];
                for (g1, c) in w.g1[(j * m1 + f) * p + j * m1..]
                    .iter()
                    .zip(&c[own.clone()])
                {
                    *step = step.add(c.mul([*g1; L]));
                }
            }
            solve_small(&w.factor[j * mm..(j + 1) * mm], &mut step);
            let now = squares(&step);
            for l in 0..L {
                moved[l] = moved[l].max_nan((now[l] - energy[j][l]).abs());
                largest[l] = largest[l].max_nan(now[l]);
            }
            energy[j] = now;
            for (step, c) in step.iter_mut().zip(&mut c[own]) {
                let to = std::array::from_fn(|l| if moves[l] { step[l] } else { c[l] });
                *step = to.sub(*c);
                *c = to;
            }
            take_step(&mut r, j, &step);
        }
        for l in 0..L {
            moves[l] = moves[l] && moved[l] > 1e-3 * largest[l];
        }
        if !moves.contains(&true) {
            break;
        }
    }
    for (i, c) in c.iter().enumerate() {
        c.store(&mut w.c1[i * g.m + at..]);
    }
}

/// Fits the first order. Fills `w.c1`, `(p, m)`.
fn backfit(g: &Hdmr, w: &mut Fitter) -> bool {
    let (p, m1) = (g.p, g.m1);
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
    let wide = g.m / LANES * LANES;
    for at in (0..wide).step_by(LANES) {
        sweep::<LANES>(g, w, at);
    }
    for at in wide..g.m {
        sweep::<1>(g, w, at);
    }
    true
}

/// Fills the rows of `w.vectors` with the eigenvectors of `G1` over the roots of their eigenvalues,
/// or with 0 for an eigenvalue up to `ROOT_EPS` of the largest, and returns the functions per input
/// that a pair needs. None if there are no eigenvalues.
fn split_first_order(x: &Bases, g: &Hdmr, w: &mut Fitter) -> Option<usize> {
    let p = g.p;
    w.vectors.copy_from_slice(&w.g1);
    if !eigen(&mut w.vectors, p, &mut w.values, &mut w.work) {
        return None;
    }
    let largest = w.values[p - 1];
    // The projection leaves a function that the cut drops in the pairs. Unless that function is 0 on
    // all rows, the pairs then need the products with the constant too.
    let mut whole = x.whole;
    for (v, row) in w.values.iter().zip(w.vectors.chunks_exact_mut(p)) {
        let kept = *v > ROOT_EPS * largest;
        if !kept && *v > p as f64 * f64::EPSILON * largest {
            whole = false;
        }
        let s = if kept { 1.0 / v.sqrt() } else { 0.0 };
        for value in row {
            *value *= s;
        }
    }
    Some(if whole { g.m1 - 1 } else { g.m1 })
}

/// Fills `w.pair.at` with `A' = G21 G1^+` and turns `w.pair.g22` into `G22 - G21 G1^+ G12`, on and
/// below the diagonal.
fn project(g: &Hdmr, w: &mut Fitter) {
    let (p, k, o) = (g.p, g.k, &mut w.pair);
    // E = G21 V' with the scaled vectors, so that G21 G1^+ G12 = E E'.
    multiply(
        NO_TRANS, TRANS, k, p, p, 1.0, &o.g21, p, &w.vectors, p, 0.0, &mut o.e, p,
    );
    multiply(
        NO_TRANS, NO_TRANS, k, p, p, 1.0, &o.e, p, &w.vectors, p, 0.0, &mut o.at, p,
    );
    gram(NO_TRANS, k, p, -1.0, &o.e, p, 1.0, &mut o.g22, k);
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

/// Solves all pairs together into `w.pair.x`, `(k, m)`. Keeps the projected block of every pair in
/// `blocks` and the right-hand side in `rhs`.
fn solve_pairs(g: &Hdmr, w: &mut Fitter) -> bool {
    let (p, k, m, m2) = (g.p, g.k, g.m, g.m2);
    let o = &mut w.pair;
    let ridge = g.ridge.max_num(ROOT_EPS);
    let mut most = 0.0f64;
    let mut own = crate::alloc::filled(g.pairs, 0.0f64);
    for j in 0..g.pairs {
        let at = j * m2;
        for f in 0..m2 {
            own[j] += o.g22[(at + f) * (k + 1)] / (g.m1 * g.m1) as f64;
            for e in 0..f + 1 {
                let v = o.g22[(at + f) * k + at + e];
                o.blocks[(at + f) * m2 + e] = v;
                o.blocks[(at + e) * m2 + f] = v;
            }
        }
        o.lam[j] = (ridge * own[j]).max_num(ROOT_EPS * o.raw[j]);
        most = most.max_num(own[j]);
    }

    // x = z2 - G21 c1 - A' (z1 - G1 c1)
    o.x.copy_from_slice(&o.z);
    multiply(
        NO_TRANS, NO_TRANS, k, m, p, -1.0, &o.g21, p, &w.c1, m, 1.0, &mut o.x, m,
    );
    multiply(
        NO_TRANS, NO_TRANS, k, m, p, -1.0, &o.at, p, &w.r1, m, 1.0, &mut o.x, m,
    );
    o.rhs.copy_from_slice(&o.x);

    for j in 0..g.pairs {
        let live = own[j] > ROOT_EPS * most;
        for i in j * m2..(j + 1) * m2 {
            if live {
                o.g22[i * (k + 1)] += o.lam[j];
            } else {
                // A pair without variance beyond the first order gets zero coefficients.
                for l in 0..i {
                    o.g22[i * k + l] = 0.0;
                }
                for l in i + 1..k {
                    o.g22[l * k + i] = 0.0;
                }
                o.g22[i * (k + 1)] = 1.0;
                o.x[i * m..(i + 1) * m].fill(0.0);
            }
        }
    }
    if !cholesky(&mut o.g22, k) {
        return false;
    }
    solve(LOWER, NO_TRANS, &o.g22, k, &mut o.x, m);
    solve(LOWER, TRANS, &o.g22, k, &mut o.x, m);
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

/// Writes `Sa` and `S`, each `(m, d + pairs)`. A term's coefficients in the bases are its own, and
/// for a pair also `-A c` on the splines.
fn write_ancova(g: &Hdmr, w: &mut Fitter, out: &mut [f64]) {
    let (p, k, m, m1, m2) = (g.p, g.k, g.m, g.m1, g.m2);
    let n = g.n as f64;
    let terms = g.d + g.pairs;
    let o = &mut w.pair;
    // y0 is the sum of all terms, ht = B1' W y0 and pair_h = (B2 - B1 A)' W y0.
    w.total.copy_from_slice(&w.c1);
    let mut pair_h = crate::alloc::copied(&o.z);
    if k > 0 {
        multiply(
            TRANS,
            NO_TRANS,
            p,
            m,
            k,
            -1.0,
            &o.at,
            p,
            &o.x,
            m,
            1.0,
            &mut w.total,
            m,
        );
        // The solved system gives this without another product with G22:
        // pair_h = z2 - A' z1 - lam x.
        multiply(
            NO_TRANS,
            NO_TRANS,
            k,
            m,
            p,
            -1.0,
            &o.at,
            p,
            &w.z,
            m,
            1.0,
            &mut pair_h,
            m,
        );
        for i in 0..k {
            let own = i * m..(i + 1) * m;
            take(&o.x[own.clone()], o.lam[i / m2], &mut pair_h[own]);
        }
    }
    symmetric_product(&w.g1, p, &w.total, m, &mut w.ht);
    if k > 0 {
        multiply(
            TRANS, NO_TRANS, p, m, k, 1.0, &o.g21, p, &o.x, m, 1.0, &mut w.ht, m,
        );
    }
    // Both with y0 - mean(y0).
    let mut mean = crate::alloc::filled(m, 0.0f64);
    for i in 0..p {
        take(&w.total[i * m..(i + 1) * m], -w.colsum[i] / n, &mut mean);
    }
    for i in 0..k {
        take(&o.x[i * m..(i + 1) * m], -o.colsum[i] / n, &mut mean);
    }
    for i in 0..p {
        take(&mean, w.colsum[i], &mut w.ht[i * m..(i + 1) * m]);
    }
    let mut sums = crate::alloc::copied(&o.colsum);
    if k > 0 {
        multiply(
            NO_TRANS, NO_TRANS, k, 1, p, -1.0, &o.at, p, &w.colsum, 1, 1.0, &mut sums, 1,
        );
    }
    for i in 0..k {
        take(&mean, sums[i], &mut pair_h[i * m..(i + 1) * m]);
    }

    let mut own = crate::alloc::filled(m, 0.0f64);
    let mut all = crate::alloc::filled(m, 0.0f64);
    let mut bx = crate::alloc::filled(m1.max(m2) * m, 0.0f64);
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
            let c = &o.x[j * m2 * m..(j + 1) * m2 * m];
            multiply(
                NO_TRANS,
                NO_TRANS,
                m2,
                m,
                m2,
                1.0,
                &o.blocks[j * m2 * m2..(j + 1) * m2 * m2],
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

/// The sizes of a fit, of order 1 without `pairs`. [`split_first_order`] gives the functions of the
/// pairs.
fn hdmr_sizes(
    pairs: bool,
    n: usize,
    m: usize,
    d: usize,
    m1: usize,
    sweeps: usize,
    ridge: f64,
) -> Hdmr {
    let p = d * m1;
    let pairs = if pairs { d * (d - 1) / 2 } else { 0 };
    Hdmr {
        n,
        d,
        m1,
        r: 0,
        m2: 0,
        p,
        k: 0,
        pairs,
        m,
        sweeps,
        ridge,
    }
}

/// Whether `b` has the columns of the inputs, with or without those of the pairs. The fit makes the
/// pairs itself.
fn fits(g: &Hdmr, b: &[f64]) -> bool {
    b.len() == g.n * g.p || b.len() == g.n * columns(g)
}

/// The columns of the inputs and of the pairs.
fn columns(g: &Hdmr) -> usize {
    g.p + g.pairs * g.m1 * g.m1
}

/// Fits the expansion to one sample of `rows`. `out` gets `Sa` and `S`. Returns the sizes of the
/// pairs, or None when a factorization failed.
fn fit_sample(
    x: &Bases,
    y: &[f64],
    rows: &[i32],
    g: &Hdmr,
    w: &mut Fitter,
    out: &mut [f64],
) -> Option<Hdmr> {
    output_ranges(y, rows, g, w);
    first_moments(x, y, g, w);
    if !backfit(g, w) {
        return None;
    }
    take_first_order(g, w);
    let mut g = *g;
    if g.pairs > 0 {
        g = g.with(split_first_order(x, &g, w)?);
        if w.pair.products.len() != HDMR_ROWS * g.k {
            w.pair = pair_buffers(&g);
        }
        pair_moments(x, y, &g, w);
        project(&g, w);
        if !solve_pairs(&g, w) {
            return None;
        }
    }
    for (mean, shift) in w.mean.iter_mut().zip(&w.shift) {
        *mean += shift / g.n as f64;
    }
    write_ancova(&g, w, out);
    Some(g)
}

/// One resample. `out` gets `Sa`, `S` and 1, or NaN and 0 when a factorization failed.
fn refit_hdmr(x: &Bases, y: &[f64], rows: &[i32], g: &Hdmr, w: &mut Fitter, out: &mut [f64]) {
    let last = out.len() - 1;
    out.fill(f64::NAN);
    out[last] = if fit_sample(x, y, rows, g, w, &mut out[..last]).is_some() {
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
    if n == 0 || m == 0 || d == 0 || m1 < 4 || rows.is_empty() || !rows.len().is_multiple_of(n) {
        return 1;
    }
    let first = rows.len() / n * (2 * m * d + 1);
    let g = hdmr_sizes(out.len() != first, n, m, d, m1, sweeps, ridge);
    let len = 2 * m * (d + g.pairs) + 1;
    if !fits(&g, b) || y.len() != n * m || out.len() != rows.len() / n * len {
        return 1;
    }
    let x = split_bases(b, n, d, m1, g.pairs > 0);
    // A few resamples per task reuse one set of buffers.
    let per = (rows.len() / n / 64).clamp(1, 16);
    par::for_each_chunk(out, per * len, |t, part| {
        let mut w = fitter(&g);
        for i in 0..part.len() / len {
            let r = t * per + i;
            refit_hdmr(
                &x,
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
    lam: f64,
    floor: f64,
    noise: &[f64],
    out: &mut [f64],
) -> bool {
    let m = out.len();
    let mut vectors = crate::alloc::copied(block);
    let mut values = crate::alloc::filled(q, 0.0f64);
    let mut work = crate::alloc::filled(34 * q, 0.0f64);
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
        let kept = values[i] / (values[i] + lam);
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
            let scale = trace / m1 as f64;
            let floor = 100.0 * f64::EPSILON * scale;
            if !ridge_loss(&block, &own, m1, g.ridge * scale, floor, &noise, &mut lost) {
                return false;
            }
        } else {
            let j = t - g.d;
            let block = &w.pair.blocks[j * m2 * m2..(j + 1) * m2 * m2];
            let own = &w.pair.rhs[j * m2 * m..(j + 1) * m2 * m];
            let trace: f64 = (0..m2).map(|i| block[i * (m2 + 1)]).sum();
            let lam = g.ridge * trace / (m1 * m1) as f64;
            if !ridge_loss(
                block,
                own,
                m2,
                lam,
                ROOT_EPS * w.pair.raw[j],
                &noise,
                &mut lost,
            ) {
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
    let mut bx = crate::alloc::filled(m1.max(m2) * m, 0.0f64);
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
            let c = &w.pair.x[at * m..(at + size) * m];
            let z = &w.pair.rhs[at * m..(at + size) * m];
            multiply(
                NO_TRANS,
                NO_TRANS,
                size,
                m,
                size,
                1.0,
                &w.pair.blocks[at * size..],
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

/// Copies the coefficients of the pairs, `c`, to those on the products of the splines.
fn by_spline(c: &[f64], x: &Bases, g: &Hdmr, to: &mut [f64]) {
    let (m, m1, r) = (g.m, g.m1, g.r);
    if r == m1 {
        to.copy_from_slice(c);
        return;
    }
    to.fill(0.0);
    for (c, to) in c
        .chunks_exact(r * r * m)
        .zip(to.chunks_exact_mut(m1 * m1 * m))
    {
        for (i, c) in c.chunks_exact(m).enumerate() {
            for (j, to) in to.chunks_exact_mut(m).enumerate() {
                let by = x.turn[i / r * m1 + j / m1] * x.turn[i % r * m1 + j % m1];
                take(c, -by, to);
            }
        }
    }
}

/// Fills `sums`, `(3, m)`, with the sums of squares of the scaled outputs about their means, of
/// what the first-order terms leave and of what all terms leave.
fn sums_of_squares(
    b: &[f64],
    x: &Bases,
    y: &[f64],
    c: &[f64],
    g: &Hdmr,
    w: &mut Fitter,
    sums: &mut [f64],
) {
    let (n, m, p, q) = (g.n, g.m, g.p, b.len() / g.n);
    let mut c1 = crate::alloc::filled(p * m, 0.0f64);
    by_function(&w.c1, g, &mut c1);
    let mut own = crate::alloc::filled(HDMR_ROWS * m, 0.0f64);
    let mut left = crate::alloc::filled(HDMR_ROWS * m, 0.0f64);
    sums.fill(0.0);
    let mut i = 0usize;
    while i < n {
        let rows = HDMR_ROWS.min(n - i);
        for k in 0..rows {
            for o in 0..m {
                own[k * m + o] = y[(i + k) * m + o] * w.scale[o] - w.mean[o];
            }
        }
        left[..rows * m].copy_from_slice(&own[..rows * m]);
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
            sums[k % m] += own[k] * own[k];
            sums[m + k % m] += left[k] * left[k];
        }
        multiply(
            NO_TRANS,
            NO_TRANS,
            rows,
            m,
            p,
            -1.0,
            &b[i * q..],
            q,
            c,
            m,
            1.0,
            &mut own[..rows * m],
            m,
        );
        if g.pairs > 0 {
            let per_row = g.d * g.r;
            let bases = if g.r < g.m1 { &x.turned } else { &x.splines };
            for (from, to) in bases[i * per_row..]
                .chunks_exact(per_row)
                .zip(w.pair.products.chunks_exact_mut(g.k))
                .take(rows)
            {
                pair_products(from, 1.0, g.r, to);
            }
            multiply(
                NO_TRANS,
                NO_TRANS,
                rows,
                m,
                g.k,
                -1.0,
                &w.pair.products,
                g.k,
                &w.pair.x,
                m,
                1.0,
                &mut own[..rows * m],
                m,
            );
        }
        for k in 0..rows * m {
            sums[2 * m + k % m] += own[k] * own[k];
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
    if n == 0 || m == 0 || d == 0 || m1 < 4 {
        return 1;
    }
    let first = 4 * m * d + 5 * m;
    let g = hdmr_sizes(out.len() != first, n, m, d, m1, sweeps, ridge);
    let (pm, terms) = (g.p * m, d + g.pairs);
    if !fits(&g, b)
        || y.len() != n * m
        || c.len() != columns(&g) * m
        || out.len() != 4 * m * terms + 5 * m
    {
        return 1;
    }
    let x = split_bases(b, n, d, m1, g.pairs > 0);
    let rows = crate::alloc::i32_indexes(n);
    let mut w = fitter(&g);
    let Some(g) = fit_sample(&x, y, &rows, &g, &mut w, &mut out[..2 * m * terms]) else {
        return 2;
    };
    by_function(&w.total, &g, &mut c[..pm]);
    if g.pairs > 0 {
        by_spline(&w.pair.x, &x, &g, &mut c[pm..]);
    }
    term_gains(&g, &mut w, &mut out[2 * m * terms..3 * m * terms]);
    out[3 * m * terms..4 * m * terms].fill(0.0);
    if losses && !ridge_losses(&g, &w, &mut out[3 * m * terms..4 * m * terms]) {
        return 2;
    }
    let at = 4 * m * terms;
    sums_of_squares(b, &x, y, c, &g, &mut w, &mut out[at + m..at + 4 * m]);
    for o in 0..m {
        out[at + o] = w.mean[o] / w.scale[o];
        out[at + 4 * m + o] = w.scale[o];
    }
    for (i, v) in c.iter_mut().enumerate() {
        *v /= w.scale[i % m];
    }
    0
}
