//! HSIC of every input with every output, its permutation test, and the products behind the total
//! index.
//!
//! The first-order part compresses each Gaussian kernel by pivoted Cholesky, `K = U U'`. With
//! centred columns `Uc`, `sum(HKH * HLH) = |Uc' Vc|^2`, so one permutation is one small matrix
//! product. A kernel too rich for that is summed pair by pair. The total index multiplies kernels of
//! all inputs, which do not compress, so it runs over tiles of the full matrices.

use crate::blas::{multiply, NO_TRANS, TRANS};
use crate::kde::{expm1_normal, Density};
use crate::par;
use crate::real::unit_of;
use crate::rows::{sum_of, sum_squares};

/// Largest diagonal entry of the remainder that is left out, over the largest one of the kernel.
const RANK_TOL: f64 = 1e-15;
/// Most columns of a factor.
const MOST_RANK: usize = 128;
/// Exponents beyond this give a kernel value of 0 at working precision.
const EXP_LIMIT: f64 = 700.0;
/// Rows and columns of one tile of the total pass.
const TILE: usize = 128;
/// Most tasks of the total pass. Each has its own sums, so the result does not depend on threads.
const TASKS: usize = 64;
/// Most samples, outputs or factor columns, because BLAS and the rows count in 32 bits.
const MOST: usize = i32::MAX as usize;

/// A permutation reaches the observed HSIC when it is at most `tie_eps(n) EPSILON / n` of
/// `sqrt(hxx hyy)` below it: jaxgsa's `_tie_tolerance`. Rounding must not decide exact ties.
fn tie_eps(n: usize) -> f64 {
    if n < 64 {
        16384.0
    } else {
        1024.0
    }
}

/// `-(c e)^2`, limited to exponents whose exponential is a normal number.
#[inline(always)]
fn exponent(c: f64, e: f64) -> f64 {
    -((c * e) * (c * e)).min(EXP_LIMIT)
}

/// `out[j] = exp(-(c (x - xs[j]))^2) + shift - means[j]`. With `shift` the mean of the kernel less
/// the mean of the row of `x`, this is a row of the centred kernel.
#[inline]
fn centred_row(xs: &[f64], means: &[f64], x: f64, c: f64, shift: f64, out: &mut [f64]) {
    for ((to, &v), &mean) in out.iter_mut().zip(xs).zip(means) {
        *to = exponent(c, x - v).exp_normal() + (shift - mean);
    }
}

/// `out[j] = exp(-(c (x - xs[j]))^2) - 1`.
fn gaussians_less_one(x: f64, xs: &[f64], c: f64, out: &mut [f64]) {
    for (to, &v) in out.iter_mut().zip(xs) {
        *to = expm1_normal(exponent(c, x - v));
    }
}

/// Pairs `i < j` of the sorted `x` whose squared distance is at most `t`.
fn pairs_within(x: &[f64], t: f64) -> usize {
    let mut found = 0;
    let mut end = 0;
    for (i, &v) in x.iter().enumerate() {
        while end < x.len() && (x[end] - v) * (x[end] - v) <= t {
            end += 1;
        }
        found += end - i - 1;
    }
    found
}

/// The squared distance of rank `rank`, from 0, among the pairs of the sorted `x`, by bisection.
fn ranked_distance(x: &[f64], rank: usize) -> f64 {
    if pairs_within(x, 0.0) > rank {
        return 0.0;
    }
    let span = x[x.len() - 1] - x[0];
    let (mut a, mut b) = (0, (span * span).to_bits());
    while b - a > 1 {
        let mid = a + (b - a) / 2;
        if pairs_within(x, f64::from_bits(mid)) > rank {
            b = mid;
        } else {
            a = mid;
        }
    }
    f64::from_bits(b)
}

/// The median of the non-zero squared distances of the sorted `x`, or 1 when there are none.
fn median_distance(x: &[f64]) -> f64 {
    let pairs = x.len() * (x.len() - 1) / 2;
    let tied = pairs_within(x, 0.0);
    if tied == pairs {
        return 1.0;
    }
    let apart = pairs - tied;
    let low = ranked_distance(x, tied + (apart - 1) / 2);
    if apart % 2 == 1 {
        return low;
    }
    0.5 * (low + ranked_distance(x, tied + apart / 2))
}

/// Subtracts the mean of each column of `u`, whose rows have length `r`.
fn centre_columns(u: &mut [f64], r: usize) {
    let n = (u.len() / r) as f64;
    let mut mean = crate::alloc::filled(r, 0.0);
    // The second pass removes the rounding error of the first mean.
    for _ in 0..2 {
        mean.fill(0.0);
        for row in u.chunks_exact(r) {
            for (sum, &v) in mean.iter_mut().zip(row) {
                *sum += v;
            }
        }
        for sum in &mut mean {
            *sum /= n;
        }
        for row in u.chunks_exact_mut(r) {
            for (v, &mean) in row.iter_mut().zip(&mean) {
                *v -= mean;
            }
        }
    }
}

/// The kernel `K` of one variable.
struct Kernel {
    /// `sqrt(1 / (2 width))`.
    c: f64,
    /// Whether it has too many columns for a factor.
    dense: bool,
    /// Columns of the factor: 0 for a dense kernel and for that of a constant variable.
    rank: usize,
    /// The centred factor, `(n, rank)`.
    factor: Vec<f64>,
    /// The mean of each row of `K`, and the mean of all of `K`.
    means: Vec<f64>,
    grand: f64,
}

impl Kernel {
    /// Builds the kernel of `x` for a width of `scale` medians, with a factor of at most `cap`
    /// columns.
    ///
    /// With `E = K - 1` and a fixed row `o`, `G[i, j] = E[i, j] - E[i, o] - E[j, o]` is positive
    /// semidefinite and has the same centred form as `K`. For a wide kernel `K` is 1 plus something
    /// small. `G` is only the small part, so factoring `G` keeps its digits.
    fn new(x: &[f64], scale: f64, cap: usize) -> Self {
        let n = x.len();
        let mut column = crate::alloc::copied(x);
        column.sort_unstable_by(f64::total_cmp);
        // Two roots, because the product under one can be too small for a number.
        let c = 1.0 / ((2.0 * scale).sqrt() * median_distance(&column).sqrt());
        let mut from = crate::alloc::filled(n, 0.0);
        gaussians_less_one(x[0], x, c, &mut from);
        let mut left = crate::alloc::collected(from.iter().map(|&v| -2.0 * v));
        let mut columns: Vec<f64> = crate::alloc::with_capacity(cap * n);
        let mut rank = 0;
        let mut least = 0.0;
        loop {
            let mut at = 0;
            for (i, &v) in left.iter().enumerate() {
                if v > left[at] {
                    at = i;
                }
            }
            if rank == 0 {
                least = RANK_TOL * left[at];
            }
            // `least` is 0 for a constant column, which has no factor to add.
            if left[at] <= least {
                break;
            }
            if rank == cap {
                return Self::dense(x, c, column);
            }
            gaussians_less_one(x[at], x, c, &mut column);
            let base = from[at];
            for (v, &from) in column.iter_mut().zip(&from) {
                *v = *v - from - base;
            }
            for before in columns.chunks_exact(n) {
                let by = before[at];
                for (v, &before) in column.iter_mut().zip(before) {
                    *v -= by * before;
                }
            }
            let root = 1.0 / left[at].sqrt();
            for (v, left) in column.iter_mut().zip(&mut left) {
                *v *= root;
                *left -= *v * *v;
            }
            columns.extend_from_slice(&column);
            left[at] = 0.0;
            rank += 1;
        }
        // K[i, j] = 1 + G[i, j] + E[i, o] + E[j, o]
        let base = 1.0 + sum_of(&from) / n as f64;
        let mut means = from;
        for v in &mut means {
            *v += base;
        }
        let mut factor = crate::alloc::filled(n * rank, 0.0);
        for (k, column) in columns.chunks_exact(n).enumerate() {
            let mean = sum_of(column) / n as f64;
            for (to, &v) in means.iter_mut().zip(column) {
                *to += mean * v;
            }
            for (row, &v) in factor.chunks_exact_mut(rank).zip(column) {
                row[k] = v;
            }
        }
        if rank > 0 {
            centre_columns(&mut factor, rank);
        }
        let grand = sum_of(&means) / n as f64;
        Kernel {
            c,
            dense: false,
            rank,
            factor,
            means,
            grand,
        }
    }

    /// The kernel of `x` without a factor. `row` is work space for one row.
    fn dense(x: &[f64], c: f64, mut row: Vec<f64>) -> Self {
        let n = x.len() as f64;
        let mean_of_row = |&v: &f64| {
            for (to, &other) in row.iter_mut().zip(x) {
                *to = exponent(c, v - other).exp_normal();
            }
            sum_of(&row) / n
        };
        let means = crate::alloc::collected(x.iter().map(mean_of_row));
        let grand = sum_of(&means) / n;
        Kernel {
            c,
            dense: true,
            rank: 0,
            factor: Vec::new(),
            means,
            grand,
        }
    }

    /// `n^2` times the HSIC of the kernel, that of `x`, with itself.
    fn own_score(&self, x: &[f64]) -> f64 {
        if self.dense {
            let mut row = crate::alloc::filled(x.len(), 0.0);
            let mut total = 0.0;
            for (i, &v) in x.iter().enumerate() {
                let shift = self.grand - self.means[i];
                centred_row(x, &self.means, v, self.c, shift, &mut row[..=i]);
                total += 2.0 * sum_squares(&row[..i], 0.0) + row[i] * row[i];
            }
            return total;
        }
        let r = self.rank;
        if r == 0 {
            return 0.0;
        }
        let u = &self.factor;
        let mut g = crate::alloc::filled(r * r, 0.0);
        multiply(
            TRANS,
            NO_TRANS,
            r,
            r,
            x.len(),
            1.0,
            u,
            r,
            u,
            r,
            0.0,
            &mut g,
            r,
        );
        sum_squares(&g, 0.0)
    }
}

/// The data of one call: `n` rows, and per variable its values and kernel.
struct Hsic<'a> {
    n: usize,
    x: &'a [&'a [f64]],
    y: &'a [&'a [f64]],
    of_x: &'a [Kernel],
    of_y: &'a [Kernel],
    /// The factors of all inputs side by side, `(n, rank)`.
    all: Vec<f64>,
    rank: usize,
}

impl Hsic<'_> {
    /// `n^2` times the HSIC of output `t` with every input, with the rows of the output in the
    /// order `row`.
    fn first_order(&self, t: usize, row: impl Fn(usize) -> usize, out: &mut [f64]) {
        let own = &self.of_y[t];
        let (r, rank) = (own.rank, self.rank);
        out.fill(0.0);
        if r > 0 && rank > 0 {
            let mut v = crate::alloc::with_capacity(self.n * r);
            for i in 0..self.n {
                let at = row(i) * r;
                v.extend_from_slice(&own.factor[at..at + r]);
            }
            let mut c = crate::alloc::filled(rank * r, 0.0);
            multiply(
                TRANS, NO_TRANS, rank, r, self.n, 1.0, &self.all, rank, &v, r, 0.0, &mut c, r,
            );
            let mut rest = c.as_slice();
            for (to, kernel) in out.iter_mut().zip(self.of_x) {
                let (part, after) = rest.split_at(kernel.rank * r);
                *to = sum_squares(part, 0.0);
                rest = after;
            }
        }
        if own.dense || self.of_x.iter().any(|k| k.dense) {
            let y = crate::alloc::collected((0..self.n).map(|i| self.y[t][row(i)]));
            let means = crate::alloc::collected((0..self.n).map(|i| own.means[row(i)]));
            self.add_dense(&y, &means, own, out);
        }
    }

    /// Adds the scores of the pairs of kernels without two factors, pair by pair. `y` and `means`
    /// are the values and the row means of the output's kernel `own`, in the order of the rows.
    fn add_dense(&self, y: &[f64], means: &[f64], own: &Kernel, out: &mut [f64]) {
        let mut a = crate::alloc::filled(self.n, 0.0);
        let mut b = crate::alloc::filled(self.n, 0.0);
        for i in 0..self.n {
            let (a, b) = (&mut a[..=i], &mut b[..=i]);
            centred_row(y, means, y[i], own.c, own.grand - means[i], a);
            for ((to, k), x) in out.iter_mut().zip(self.of_x).zip(self.x) {
                if !(k.dense || own.dense) {
                    continue;
                }
                centred_row(x, &k.means, x[i], k.c, k.grand - k.means[i], b);
                for (b, &a) in b.iter_mut().zip(&*a) {
                    *b *= a;
                }
                *to += 2.0 * sum_of(&b[..i]) + b[i];
            }
        }
    }

    /// Adds the sums of the tile from row `top` and column `left` on to `out`, `(d + 1, m)`: per
    /// output the product of its centred kernel with the augmented kernels `1 + HKH` of all inputs
    /// but one, and last of all inputs.
    fn add_tile(&self, top: usize, left: usize, w: &mut Tile, out: &mut [f64]) {
        let (d, m) = (self.x.len(), self.y.len());
        let rows = top..self.n.min(top + TILE);
        let cols = left..self.n.min(left + TILE);
        let size = rows.len() * cols.len();
        let fill = |xs: &[&[f64]], kernels: &[Kernel], lift: f64, to: &mut [f64]| {
            for ((x, k), to) in xs.iter().zip(kernels).zip(to.chunks_exact_mut(size)) {
                for (i, to) in rows.clone().zip(to.chunks_exact_mut(cols.len())) {
                    let shift = lift + k.grand - k.means[i];
                    centred_row(
                        &x[cols.clone()],
                        &k.means[cols.clone()],
                        x[i],
                        k.c,
                        shift,
                        to,
                    );
                }
            }
        };
        fill(self.x, self.of_x, 1.0, &mut w.a);
        fill(self.y, self.of_y, 0.0, &mut w.q);
        // p[e] = product of a[0..e], then times the product of a[e+1..].
        w.p[..size].fill(if top == left { 1.0 } else { 2.0 });
        for (e, a) in w.a.chunks_exact(size).take(d).enumerate() {
            let (before, after) = w.p[e * size..(e + 2) * size].split_at_mut(size);
            for ((to, &p), &a) in after.iter_mut().zip(&*before).zip(a) {
                *to = p * a;
            }
        }
        let back = &mut w.back[..size];
        back.fill(1.0);
        for e in (0..d).rev() {
            let (p, a) = (&mut w.p[e * size..][..size], &w.a[e * size..][..size]);
            for ((p, back), &a) in p.iter_mut().zip(&mut *back).zip(a) {
                *p *= *back;
                *back *= a;
            }
        }
        multiply(
            NO_TRANS,
            TRANS,
            d + 1,
            m,
            size,
            1.0,
            &w.p,
            size,
            &w.q,
            size,
            1.0,
            out,
            m,
        );
    }

    /// All sums of the total pass, `(d + 1, m)`.
    fn total_sums(&self) -> Vec<f64> {
        let (d, m) = (self.x.len(), self.y.len());
        let len = (d + 1) * m;
        let blocks = self.n.div_ceil(TILE);
        let tasks = (blocks * (blocks + 1) / 2).min(TASKS);
        let mut parts = crate::alloc::filled(tasks * len, 0.0);
        par::for_each_chunk(&mut parts, len, |task, part| {
            let mut w = Tile::new(self.n.min(TILE), d, m);
            let tiles = (0..blocks).flat_map(|i| (0..=i).map(move |j| (i, j)));
            for (i, j) in tiles.skip(task).step_by(tasks) {
                self.add_tile(i * TILE, j * TILE, &mut w, part);
            }
        });
        let mut out = crate::alloc::filled(len, 0.0);
        for part in parts.chunks_exact(len) {
            for (to, &v) in out.iter_mut().zip(part) {
                *to += v;
            }
        }
        out
    }
}

/// Work space for one tile: the kernels of the inputs, the products, the kernels of the outputs and
/// the product of the last inputs.
struct Tile {
    a: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    back: Vec<f64>,
}

impl Tile {
    fn new(side: usize, d: usize, m: usize) -> Self {
        let size = side * side;
        Tile {
            a: crate::alloc::filled(d * size, 0.0),
            p: crate::alloc::filled((d + 1) * size, 0.0),
            q: crate::alloc::filled(m * size, 0.0),
            back: crate::alloc::filled(size, 0.0),
        }
    }
}

/// Puts the factors of `kernels` side by side and returns them with their number of columns.
fn join_factors(kernels: &[Kernel], n: usize) -> (Vec<f64>, usize) {
    let rank = kernels.iter().map(|k| k.rank).sum();
    let mut all = crate::alloc::with_capacity(n * rank);
    for i in 0..n {
        for k in kernels {
            all.extend_from_slice(&k.factor[i * k.rank..(i + 1) * k.rank]);
        }
    }
    (all, rank)
}

/// `x` is `(d, n)` and `y` `(m, n)`, one variable per row, without NaN or infinity. `perms` is
/// `(m, b, n)`. `scale` is the squared bandwidth multiplier. `out` is `(m, 3 d + 2) + (d)`: per
/// output the HSIC with each input, the exceedance counts, the total-index values without each
/// input, that of all inputs, and the output's own HSIC; at the end the own HSIC of each input.
/// Returns 0, or 1 when a size does not match, a value is not finite or a
/// permutation has a row outside the sample.
#[allow(clippy::too_many_arguments)]
pub fn hsic(
    y: &[f64],
    x: &[f64],
    perms: &[i32],
    n: usize,
    d: usize,
    m: usize,
    b: usize,
    scale: f64,
    out: &mut [f64],
) -> i32 {
    let product = |sizes: [usize; 3]| sizes.iter().try_fold(1usize, |p, &v| p.checked_mul(v));
    let len = d.saturating_mul(3).saturating_add(2);
    let out_len = m.checked_mul(len).and_then(|v| v.checked_add(d));
    let Some(scores_len) = b.checked_add(1).and_then(|v| product([m, v, d])) else {
        return 1;
    };
    if !(2..=MOST).contains(&n)
        || !(1..=MOST / MOST_RANK).contains(&d)
        || !(1..=MOST).contains(&m)
        || b == 0
        || product([n, d, 1]) != Some(x.len())
        || product([n, m, 1]) != Some(y.len())
        || product([m, b, n]) != Some(perms.len())
        || out_len != Some(out.len())
        || !x.iter().chain(y).all(|v| v.is_finite())
        || !perms.iter().all(|&i| (i as usize) < n)
    {
        return 1;
    }
    let nn = n as f64 * n as f64;
    let cap = ((4.0 * n as f64).sqrt() as usize).min(n).min(MOST_RANK);
    let columns: Vec<&[f64]> = x.chunks_exact(n).chain(y.chunks_exact(n)).collect();
    let (kernels, own): (Vec<Kernel>, Vec<f64>) = par::map(&columns, |x| {
        let k = Kernel::new(x, scale, cap);
        let own = k.own_score(x) / nn;
        (k, own)
    })
    .into_iter()
    .unzip();
    let (x, y) = columns.split_at(d);
    let (of_x, of_y) = kernels.split_at(d);
    let (own_x, own_y) = own.split_at(d);
    let (all, rank) = join_factors(of_x, n);
    let g = Hsic {
        n,
        x,
        y,
        of_x,
        of_y,
        all,
        rank,
    };
    // Score 0 of an output is the observed one.
    let mut scores = crate::alloc::filled(scores_len, 0.0);
    par::for_each_chunk(&mut scores, d, |s, part| {
        let (t, k) = (s / (b + 1), s % (b + 1));
        if k == 0 {
            g.first_order(t, |i| i, part);
        } else {
            let perm = &perms[(t * b + k - 1) * n..][..n];
            g.first_order(t, |i| perm[i] as usize, part);
        }
    });
    let total = g.total_sums();
    let (of_outputs, of_inputs) = out.split_at_mut(m * len);
    of_inputs.copy_from_slice(own_x);
    let slack = tie_eps(n) * f64::EPSILON / n as f64;
    let outputs = of_outputs
        .chunks_exact_mut(len)
        .zip(scores.chunks_exact((b + 1) * d));
    for (t, (out, scores)) in outputs.enumerate() {
        let (seen, drawn) = scores.split_at(d);
        for j in 0..d {
            let seen = seen[j] / nn;
            let least = seen - slack * (own_x[j].sqrt() * own_y[t].sqrt());
            let reached = drawn.chunks_exact(d).filter(|v| v[j] / nn >= least);
            out[j] = seen;
            out[d + j] = reached.count() as f64;
            out[2 * d + j] = total[j * m + t] / nn;
        }
        out[3 * d] = total[d * m + t] / nn;
        out[3 * d + 1] = own_y[t];
    }
    0
}

/// Whether the median of the non-zero squared distances of `x` is below `ratio` times its variance.
/// Values that are not finite do not count.
fn is_near_tied(x: &[f64], ratio: f64) -> bool {
    let mut own = crate::alloc::with_capacity(x.len());
    own.extend(x.iter().copied().filter(|v| v.is_finite()));
    let n = own.len();
    if n < 2 {
        return false;
    }
    // With values around 1, no square leaves the range of the numbers.
    let unit = unit_of(own.iter().fold(0.0, |most, v| v.abs().max(most)));
    for v in &mut own {
        *v *= unit;
    }
    own.sort_unstable_by(f64::total_cmp);
    let least = ratio * sum_squares(&own, sum_of(&own) / n as f64) / n as f64;
    let tied = pairs_within(&own, 0.0);
    let apart = n * (n - 1) / 2 - tied;
    if apart == 0 || least.is_nan() || least < 0.0 {
        return false;
    }
    // Counting the close pairs rules out most columns without the median.
    2 * (pairs_within(&own, least) - tied) >= apart && median_distance(&own) < least
}

/// Sets `out` to 1 for each row of `x`, `(v, n)`, that [`is_near_tied`], and to 0 for the others.
/// Returns 0, or 1 when a size does not match.
pub fn near_ties(x: &[f64], n: usize, ratio: f64, out: &mut [i32]) -> i32 {
    if n == 0 || n.checked_mul(out.len()) != Some(x.len()) {
        return 1;
    }
    par::for_each_chunk(out, 1, |v, to| {
        to[0] = i32::from(is_near_tied(&x[v * n..][..n], ratio));
    });
    0
}
