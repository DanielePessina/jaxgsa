//! Percentile bootstrap intervals. A resample is a row of counts, how often each design group was
//! drawn, and every index is a function of count-weighted means. So one matrix product, counts
//! times per-group features, gives all resamples.

use crate::blas::{multiply, NO_TRANS};
use crate::design::{centres, mean_of, sums, Design};
use crate::par;
use crate::quant::quantile;
use crate::real::Real;
use crate::rng::{place, random_word, row_seed};
use crate::rows::{set_cross, set_square};

/// Most values in one count or feature matrix (64 MB in float64).
const MATRIX: usize = 8388608;

/// jaxgsa's rule for its warning: a draw above `LARGE_INDEX` that divides by less than
/// `NEAR_CONSTANT` of the output variance.
const LARGE_INDEX: f64 = 10.0;
const NEAR_CONSTANT: f64 = 1e-5;

/// `n` draws with replacement, two from each number of the stream, counted into `row`.
fn count_row<T: Real>(seed: u64, n: usize, row: &mut [T]) {
    row.fill(T::ZERO);
    let half = n.div_ceil(2);
    for i in 0..half {
        let z = random_word(seed, i as u64);
        let a = place(z >> 32, n as u64) as usize;
        row[a] = row[a] + T::ONE;
        if 2 * i + 1 < n {
            let at = place(z & 0xFFFF_FFFF, n as u64) as usize;
            row[at] = row[at] + T::ONE;
        }
    }
}

/// Fills the feature rows of the groups from `g0`, for the slices `lo..hi`.
#[allow(clippy::too_many_arguments)]
fn features<T: Real>(
    y: &[T],
    g: Design,
    g0: usize,
    lo: usize,
    hi: usize,
    mean: &[T],
    out: &mut [T],
) {
    let w = hi - lo;
    let d = g.d;
    let st = g.st;
    let width = g.features() * w;
    let c = &mean[lo..hi];
    for i in 0..out.len() / width {
        let o = i * width;
        let r = (g0 + i) * g.step() * st;
        let a = &y[r + lo..r + hi];
        let rb = r + (g.step() - 1) * st;
        let b = &y[rb + lo..rb + hi];
        for s in 0..w {
            let ac = a[s] - c[s];
            let bc = b[s] - c[s];
            out[o + s] = ac + bc;
            out[o + w + s] = ac * ac + bc * bc;
            if g.second {
                out[o + (2 + 2 * d) * w + s] = ac * bc;
            }
        }
        for j in 0..d {
            let ab = &y[r + (j + 1) * st + lo..r + (j + 1) * st + hi];
            let f = o + (2 + j) * w;
            set_cross(&mut out[f..f + w], a, b, ab, c);
            set_square(&mut out[f + d * w..f + d * w + w], a, ab);
        }
        if g.second {
            let mut f = o + (3 + 2 * d) * w;
            for j in 0..d {
                let abj = r + (j + 1) * st + lo;
                let mut k = j + 1;
                while k < d {
                    let abk = r + (k + 1) * st + lo;
                    for s in 0..w {
                        let p = (y[abj + d * st + s] - c[s]) * (y[abk + s] - c[s]);
                        out[f + s] =
                            T::f(0.5) * (p + (y[abk + d * st + s] - c[s]) * (y[abj + s] - c[s]));
                    }
                    f += w;
                    k += 1;
                }
            }
        }
    }
}

/// Whether the groups a resample drew are constant in slice `s`.
fn is_constant_draw<T: Real>(y: &[T], g: Design, s: usize, count: &[T]) -> bool {
    let mut first: Option<T> = None;
    for (i, &c) in count.iter().enumerate().take(g.n) {
        if c > T::ZERO {
            let r = i * g.step() * g.st + s;
            let v = first.unwrap_or(y[r]);
            first = Some(v);
            if y[r] != v || y[r + (g.step() - 1) * g.st] != v {
                return false;
            }
        }
    }
    true
}

/// `1 / variance` of slice `lo + s` for each resample in `m`, NaN where the variance is zero or
/// below the normal numbers.
#[allow(clippy::too_many_arguments)]
fn inverse_variance<T: Real>(
    y: &[T],
    g: Design,
    slice: usize,
    s: usize,
    w: usize,
    m: &[T],
    counts: &[T],
    out: &mut [T],
) {
    let width = g.features() * w;
    let n_t = T::usz(g.n);
    let tiny_limit = T::TINY_DRAW;
    for i in 0..out.len() {
        let pm = m[i * width + s] / (T::f(2.0) * n_t);
        let e2 = m[i * width + w + s] / (T::f(2.0) * n_t);
        let v = e2 - pm * pm;
        let tiny = v <= tiny_limit * e2;
        let constant = tiny && is_constant_draw(y, g, slice, &counts[i * g.n..(i + 1) * g.n]);
        out[i] = if v >= T::MIN_POSITIVE && !constant {
            T::ONE / v
        } else {
            T::NAN
        };
    }
}

/// One index of one slice, for each resample in `m`.
#[allow(clippy::too_many_arguments)]
fn index_draws<T: Real>(
    g: Design,
    q: usize,
    s: usize,
    w: usize,
    m: &[T],
    inv: &[T],
    out: &mut [T],
) {
    let d = g.d;
    let width = g.features() * w;
    let n_t = T::usz(g.n);
    if q < 2 * d {
        let scale = if q < d { T::ONE / n_t } else { T::f(0.5) / n_t };
        for i in 0..out.len() {
            out[i] = m[i * width + (2 + q) * w + s] * scale * inv[i];
        }
        return;
    }
    let mut j = 0usize;
    let mut p = q - 2 * d;
    while p >= d - 1 - j {
        p -= d - 1 - j;
        j += 1;
    }
    let k = j + 1 + p;
    for i in 0..out.len() {
        let r = i * width + s;
        let t =
            m[r + (3 + q) * w] - m[r + (2 + 2 * d) * w] - m[r + (2 + j) * w] - m[r + (2 + k) * w];
        out[i] = t / n_t * inv[i];
    }
}

/// The lower and upper endpoint of `draws` without its NaNs, then how many NaNs an index with
/// some usable draws has, and how many draws are above `LARGE_INDEX`.
fn interval<T: Real>(draws: &mut [T], level: T, out: &mut [T]) {
    let mut kept = 0usize;
    let mut large = 0usize;
    for i in 0..draws.len() {
        let x = draws[i];
        if !x.is_nan() {
            draws[kept] = x;
            kept += 1;
            if x.abs() > T::f(LARGE_INDEX) {
                large += 1;
            }
        }
    }
    out[2] = if kept > 0 {
        T::usz(draws.len() - kept)
    } else {
        T::ZERO
    };
    out[3] = T::usz(large);
    let tail = (T::ONE - level) / T::f(2.0);
    out[0] = quantile(&mut draws[..kept], tail);
    out[1] = quantile(&mut draws[..kept], T::ONE - tail);
}

/// Where the counts of the resamples come from.
#[derive(Clone, Copy)]
enum Source {
    Seed(u64),
    Given,
}

/// Computes the draws of the slices `lo..hi` into `draws`, `(indices, hi - lo, r)`. `rb` resamples
/// go through the matrix product together. `counts` holds one block, or all of them when given.
#[allow(clippy::too_many_arguments)]
fn draw_slices<T: Real>(
    y: &[T],
    g: Design,
    lo: usize,
    hi: usize,
    mean: &[T],
    r: usize,
    rb: usize,
    source: Source,
    counts: &mut [T],
    inv: &mut [T],
    draws: &mut [T],
) {
    let w = hi - lo;
    let n = g.n;
    let width = g.features() * w;
    let mut feats = crate::alloc::filled(n * width, T::ZERO);
    let row_step = (32768 / width).max(1);
    par::for_each_chunk(&mut feats, row_step * width, |t, part| {
        features(y, g, t * row_step, lo, hi, mean, part);
    });
    let mut m = crate::alloc::filled(rb * width, T::ZERO);
    let seed = match source {
        Source::Seed(seed) => Some(seed),
        Source::Given => None,
    };
    let mut r0 = 0usize;
    while r0 < r {
        let len = rb.min(r - r0);
        if let Some(seed) = seed {
            let per = (32768 / n).max(1);
            // One block that holds every resample is drawn once and reused by the later slices.
            if rb < r || lo == 0 {
                let block = &mut counts[..len * n];
                par::for_each_chunk(block, per * n, |t, part| {
                    for i in 0..part.len() / n {
                        let row = &mut part[i * n..(i + 1) * n];
                        let at = r0 + t * per + i;
                        count_row(row_seed(seed, at as u64), n, row);
                    }
                });
            }
        }
        let c = &counts[..len * n];
        multiply(
            NO_TRANS,
            NO_TRANS,
            len,
            width,
            n,
            T::ONE,
            c,
            n,
            &feats,
            width,
            T::ZERO,
            &mut m,
            width,
        );
        par::for_each_chunk(inv, r, |s, part| {
            inverse_variance(y, g, lo + s, s, w, &m, c, &mut part[r0..r0 + len]);
        });
        let inv_ro: &[T] = inv;
        par::for_each_chunk(draws, r, |t, part| {
            let s = t % w;
            index_draws(
                g,
                t / w,
                s,
                w,
                &m,
                &inv_ro[s * r + r0..s * r + r0 + len],
                &mut part[r0..r0 + len],
            );
        });
        r0 += len;
    }
}

/// The mean of each slice over every design row, as the point estimate uses it.
fn means<T: Real>(y: &[T], g: Design) -> Vec<T> {
    let c = centres(y, g);
    let acc = sums(y, g, &c);
    let mut m = crate::alloc::filled(g.st, T::ZERO);
    for s in 0..g.st {
        m[s] = c[s] + mean_of(&acc, g, s);
    }
    m
}

/// The variance of slice `s` over every design row.
fn slice_variance<T: Real>(y: &[T], g: Design, s: usize, mean: T) -> T {
    let rows = g.n * g.step();
    let mut t = T::ZERO;
    for i in 0..rows {
        let e = y[i * g.st + s] - mean;
        t = t + e * e;
    }
    t / T::usz(rows)
}

/// Percentile intervals at `level` from `r` seeded resamples. `out` is `(indices, st, 2)`, with S1,
/// ST and then the pairs `j < k` of S2. `stats` is `3 + 2 r` long.
#[allow(clippy::too_many_arguments)]
pub fn bootstrap<T: Real>(
    y: &[T],
    n: usize,
    d: usize,
    st: usize,
    second: bool,
    r: usize,
    seed: u64,
    level: T,
    out: &mut [T],
    stats: &mut [T],
) -> i32 {
    let g = Design { n, d, st, second };
    if !g.valid(y.len()) || r == 0 || out.len() != g.indices() * st * 2 || stats.len() != 3 + 2 * r
    {
        return 1;
    }
    let q = g.indices();
    let rb = (MATRIX / n).clamp(1, r);
    let sb = (MATRIX / (n.max(r) * g.features())).clamp(1, st);
    stats.fill(T::ZERO);
    let mut counts = crate::alloc::filled(rb * n, T::ZERO);
    let mean = means(y, g);
    let mut lo = 0usize;
    while lo < st {
        let w = sb.min(st - lo);
        let mut draws = crate::alloc::filled(q * w * r, T::ZERO);
        let mut inv = crate::alloc::filled(w * r, T::ZERO);
        draw_slices(
            y,
            g,
            lo,
            lo + w,
            &mean,
            r,
            rb,
            Source::Seed(seed),
            &mut counts,
            &mut inv,
            &mut draws,
        );
        // Each task keeps its draws and its results side by side.
        let mut ends = crate::alloc::filled(q * w * 4, T::ZERO);
        let draws_ro: &[T] = &draws;
        par::for_each_chunk(&mut ends, 4, |t, part| {
            let mut mine = crate::alloc::copied(&draws_ro[t * r..(t + 1) * r]);
            interval(&mut mine, level, part);
        });
        for t in 0..q * w {
            let at = (t / w * st + lo + t % w) * 2;
            out[at] = ends[4 * t];
            out[at + 1] = ends[4 * t + 1];
            let mine = &draws[t * r..(t + 1) * r];
            if ends[4 * t + 2] > T::ZERO {
                let bucket = (t / w / d).min(2);
                stats[bucket] = stats[bucket] + ends[4 * t + 2];
                for i in 0..r {
                    if mine[i].is_nan() {
                        stats[3 + i] = T::ONE;
                    }
                }
            }
            if ends[4 * t + 3] > T::ZERO {
                let s = t % w;
                let limit = T::f(NEAR_CONSTANT) * slice_variance(y, g, lo + s, mean[lo + s]);
                for i in 0..r {
                    if mine[i].abs() > T::f(LARGE_INDEX) && T::ONE / inv[s * r + i] < limit {
                        stats[3 + r + i] = stats[3 + r + i] + T::ONE;
                    }
                }
            }
        }
        lo += w;
    }
    0
}

/// The draws themselves, `(indices, st, r)`, for counts given as `(r, n)`.
#[allow(clippy::too_many_arguments)]
pub fn draws_of<T: Real>(
    y: &[T],
    n: usize,
    d: usize,
    st: usize,
    second: bool,
    counts: &[T],
    out: &mut [T],
) -> i32 {
    let g = Design { n, d, st, second };
    let r = counts.len() / n.max(1);
    if !g.valid(y.len()) || r == 0 || out.len() != g.indices() * st * r {
        return 1;
    }
    let mut own = crate::alloc::copied(counts);
    let mut inv = crate::alloc::filled(st * r, T::ZERO);
    let mean = means(y, g);
    draw_slices(
        y,
        g,
        0,
        st,
        &mean,
        r,
        r,
        Source::Given,
        &mut own,
        &mut inv,
        out,
    );
    0
}
