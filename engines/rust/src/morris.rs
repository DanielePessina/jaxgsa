//! The Morris kernel: the elementary effects of each input on each output, and their mean, the mean
//! of their sizes and their deviation, on the sample and on resamples of its trajectories.

use crate::blas::{multiply, NO_TRANS, TRANS};
use crate::par;
use crate::real::Real;
use crate::rows::{sum_of, sum_squares};

/// From this many resamples on, one matrix product gives the sums of all of them.
const PRODUCT: usize = 8;
/// Effects, or draws of one measure, per task.
const SCREEN: usize = 65536;
/// A resample variance below this share of the mean square it comes from has lost digits to the
/// subtraction.
const CANCELLED: f64 = 1e-2;
/// Most values in one count or feature matrix (64 MB in float64).
const MATRIX: usize = 8388608;
const VERY_LARGE: f64 = <f64 as Real>::VERY_LARGE;
const SCALE_DOWN: f64 = <f64 as Real>::SCALE_DOWN;

/// Fills the rows of `e`, one column of the result each, from column `first` on. Column `j s + k`
/// holds the effects of input `j` on output `k`, one per trajectory, times `factor[k]`.
#[allow(clippy::too_many_arguments)]
fn load_effects(
    y: &[f64],
    after: &[i32],
    before: &[i32],
    delta: &[f64],
    factor: &[f64],
    d: usize,
    first: usize,
    e: &mut [f64],
) {
    let r = delta.len() / d;
    let s = factor.len();
    for i in 0..r {
        let mut j = first / s;
        let mut k = first % s;
        let mut at = i;
        while at < e.len() {
            let c = i * d + j;
            let change = y[after[c] as usize * s + k] - y[before[c] as usize * s + k];
            e[at] = change / delta[c] * factor[k];
            at += r;
            k += 1;
            if k == s {
                k = 0;
                j += 1;
            }
        }
    }
}

/// Multiplies the effects by `SCALE_DOWN` if their squares could overflow. Returns the factor.
pub fn shrink_effects(e: &mut [f64]) -> f64 {
    let mut most = 0.0f64;
    for &v in e.iter() {
        let size = v.abs();
        if size > most && size < f64::INFINITY {
            most = size;
        }
    }
    if most <= VERY_LARGE {
        return 1.0;
    }
    for v in e.iter_mut() {
        *v *= SCALE_DOWN;
    }
    SCALE_DOWN
}

/// The deviation for a variance, where one below `least` counts as 0.
fn deviation_of(variance: f64, least: f64) -> f64 {
    if variance < least {
        0.0
    } else {
        variance.sqrt()
    }
}

/// The mean, the mean size and the sample deviation of `x`, whose signs it removes.
fn measures_of(x: &mut [f64], least: f64) -> (f64, f64, f64) {
    let r = x.len() as f64;
    let mean = sum_of(x) / r;
    let deviation = deviation_of(sum_squares(x, mean) / (r - 1.0), least);
    for v in x.iter_mut() {
        *v = v.abs();
    }
    (mean, sum_of(x) / r, deviation)
}

/// For the matrix product: per column of effects its distance from the mean, its size and the
/// square of the distance, one row of `r` each. Writes the means.
fn effect_features(e: &[f64], r: usize, centre: &mut [f64]) -> Vec<f64> {
    let mut f = crate::alloc::filled(3 * e.len(), 0.0f64);
    for c in 0..centre.len() {
        let x = &e[c * r..(c + 1) * r];
        centre[c] = sum_of(x) / r as f64;
        if centre[c].is_finite() {
            for i in 0..r {
                let v = x[i] - centre[c];
                f[3 * c * r + i] = v;
                f[(3 * c + 1) * r + i] = x[i].abs();
                f[(3 * c + 2) * r + i] = v * v;
            }
        }
    }
    f
}

/// The Morris measures on resamples of the trajectories.
#[allow(clippy::too_many_arguments)]
pub fn morris(
    y: &[f64],
    after: &[i32],
    before: &[i32],
    delta: &[f64],
    factor: &[f64],
    rows: &[i32],
    d: usize,
    least: f64,
    out: &mut [f64],
) -> i32 {
    if d == 0
        || delta.is_empty()
        || !delta.len().is_multiple_of(d)
        || after.len() != delta.len()
        || before.len() != delta.len()
    {
        return 1;
    }
    let r = delta.len() / d;
    let s = factor.len();
    if r < 2
        || s == 0
        || !y.len().is_multiple_of(s)
        || rows.is_empty()
        || !rows.len().is_multiple_of(r)
    {
        return 1;
    }
    let b = rows.len() / r;
    if out.len() != 3 * d * s * b {
        return 1;
    }
    let wide = (SCREEN / r.max(b)).clamp(1, d * s);
    let block = if b < PRODUCT {
        b
    } else {
        (MATRIX / r).clamp(1, b)
    };
    let mut first = 0usize;
    while first < b {
        let len = block.min(b - first);
        let drawn = &rows[first * r..(first + len) * r];
        let product = len >= PRODUCT;
        let mut counts = crate::alloc::filled(if product { len * r } else { 0 }, 0.0f64);
        if product {
            par::for_each_chunk(&mut counts, r, |a, row| {
                for &idx in &drawn[a * r..(a + 1) * r] {
                    row[idx as usize] += 1.0;
                }
            });
        }
        par::for_each_chunk(out, wide * 3 * b, |task, part| {
            let w = part.len() / (3 * b);
            let mut e = crate::alloc::filled(w * r, 0.0f64);
            load_effects(y, after, before, delta, factor, d, task * wide, &mut e);
            let mut back = crate::alloc::filled(w, 1.0f64);
            for c in 0..w {
                back[c] = shrink_effects(&mut e[c * r..(c + 1) * r]);
            }
            let mut centre = crate::alloc::filled(w, f64::NAN);
            let mut sums = crate::alloc::filled(if product { len * 3 * w } else { 0 }, 0.0f64);
            if product {
                let f = effect_features(&e, r, &mut centre);
                multiply(
                    NO_TRANS,
                    TRANS,
                    len,
                    3 * w,
                    r,
                    1.0 / r as f64,
                    &counts,
                    r,
                    &f,
                    r,
                    0.0,
                    &mut sums,
                    3 * w,
                );
            }
            let mut own = crate::alloc::filled(r, 0.0f64);
            for c in 0..w {
                let effects = &e[c * r..(c + 1) * r];
                for a in 0..len {
                    let mut mean = 0.0f64;
                    let mut size = 0.0f64;
                    let mut deviation = 0.0f64;
                    let mut direct = !centre[c].is_finite();
                    if !direct {
                        let at = (a * w + c) * 3;
                        let shift = sums[at];
                        let square = sums[at + 2];
                        let variance = square - shift * shift;
                        mean = centre[c] + shift;
                        size = sums[at + 1];
                        deviation = deviation_of(variance * r as f64 / (r - 1) as f64, least);
                        direct = variance < CANCELLED * square;
                    }
                    if direct {
                        for i in 0..r {
                            own[i] = effects[rows[(first + a) * r + i] as usize];
                        }
                        let (m, z, v) = measures_of(&mut own, least);
                        mean = m;
                        size = z;
                        deviation = v;
                    }
                    let to = 3 * c * b + first + a;
                    part[to] = mean / back[c];
                    part[to + b] = size / back[c];
                    part[to + 2 * b] = deviation / back[c];
                }
            }
        });
        first += len;
    }
    0
}
