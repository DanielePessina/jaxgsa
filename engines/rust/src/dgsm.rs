//! The DGSM kernel: the mean derivative and the mean squared derivative of each output along each
//! input, and the two bounds on the total Sobol index, on the sample and on resamples of its rows.

use crate::blas::{multiply, NO_TRANS, TRANS};
use crate::morris::shrink_effects;
use crate::par;
use crate::real::Real;
use crate::rows::{sum_of, sum_squares};

/// Values per task.
const TASK: usize = 65536;
/// A resample variance below this share of the mean square it comes from has lost digits to the
/// subtraction.
const CANCELLED: f64 = 1e-2;
/// Most values in one count matrix (64 MB).
const MATRIX: usize = 8388608;
/// Numbers per output before the variances of its resamples: scale, 1 if constant, variance.
const ABOUT: usize = 3;

/// The columns of `a`, `(n, m)`, from `first` on, as rows of a `(w, n)` matrix.
fn load<T: Real>(a: &[T], m: usize, first: usize, w: usize) -> Vec<f64> {
    let n = a.len() / m;
    let mut x = crate::alloc::filled(w * n, 0.0f64);
    for (i, row) in a.chunks_exact(m).enumerate() {
        for (c, v) in row[first..first + w].iter().enumerate() {
            x[c * n + i] = v.to_f64();
        }
    }
    x
}

/// The means of the rows of `x`, `(w, n)`, and of their squares, `(b, 2, w)`, over the resamples in
/// `counts`, `(b, n)`. Without resamples, over the sample.
fn moments(x: &[f64], n: usize, counts: &[f64]) -> Vec<f64> {
    let w = x.len() / n;
    let b = (counts.len() / n).max(1);
    let mut out = crate::alloc::filled(2 * w * b, 0.0f64);
    if counts.is_empty() {
        for (c, x) in x.chunks_exact(n).enumerate() {
            out[c] = sum_of(x) / n as f64;
            out[w + c] = sum_squares(x, 0.0) / n as f64;
        }
        return out;
    }
    let mut f = crate::alloc::filled(2 * x.len(), 0.0f64);
    let (values, squares) = f.split_at_mut(x.len());
    values.copy_from_slice(x);
    for (to, v) in squares.iter_mut().zip(x) {
        *to = v * v;
    }
    let share = 1.0 / n as f64;
    multiply(
        NO_TRANS,
        TRANS,
        b,
        2 * w,
        n,
        share,
        counts,
        n,
        &f,
        n,
        0.0,
        &mut out,
        2 * w,
    );
    out
}

/// The variance of the values that a resample drew, 0 if they are all equal.
fn variance_of(x: &[f64], drawn: &[i32]) -> f64 {
    let base = x[drawn[0] as usize];
    let mut own = crate::alloc::filled(drawn.len(), 0.0f64);
    for (to, &i) in own.iter_mut().zip(drawn) {
        *to = x[i as usize] - base;
    }
    let mean = sum_of(&own) / own.len() as f64;
    sum_squares(&own, mean) / own.len() as f64
}

/// Writes the numbers of the outputs from `first` on, `ABOUT + b` for each.
fn spread_of<T: Real>(
    y: &[T],
    s: usize,
    first: usize,
    drawn: &[i32],
    counts: &[f64],
    to: &mut [f64],
) {
    let n = y.len() / s;
    let b = counts.len() / n;
    let w = to.len() / (ABOUT + b);
    let mut x = load(y, s, first, w);
    for (own, to) in x.chunks_exact_mut(n).zip(to.chunks_exact_mut(ABOUT + b)) {
        to[1] = f64::from(u8::from(own.iter().all(|v| *v == own[0])));
        to[0] = shrink_effects(own);
        // The mean rounds. The second pass removes that error.
        for _ in 0..2 {
            let mean = sum_of(own) / n as f64;
            for v in own.iter_mut() {
                *v -= mean;
            }
        }
        to[2] = sum_squares(own, 0.0) / n as f64;
    }
    if b == 0 {
        return;
    }
    let found = moments(&x, n, counts);
    for (c, to) in to.chunks_exact_mut(ABOUT + b).enumerate() {
        for a in 0..b {
            let (shift, square) = (found[2 * a * w + c], found[(2 * a + 1) * w + c]);
            let mut variance = square - shift * shift;
            if variance < CANCELLED * square {
                variance = variance_of(&x[c * n..(c + 1) * n], &drawn[a * n..(a + 1) * n]);
            }
            to[ABOUT + a] = variance;
        }
    }
}

/// `y`, `(n, s)`, holds the outputs, and `jac`, `(n, s, d)`, their derivatives. `rows`, `(b, n)`,
/// holds the rows of the resamples; without any, the estimates are those of the sample, and `b` is 1.
/// `poincare` and `spread` hold the Poincare constant and the variance of each input. `out`,
/// `(s, d, 4, b)`, receives the mean squared derivative, the mean derivative, the upper bound and the
/// lower bound, for the outputs over their deviation if `standardize`. `about`, `(s, 2)`, receives
/// the variance of each output, and 1 if it is constant or below the smallest normal number of `T`:
/// its bounds are then NaN. Returns 0, or 1 when a size does not match.
#[allow(clippy::too_many_arguments)]
pub fn dgsm<T: Real>(
    y: &[T],
    jac: &[T],
    rows: &[i32],
    poincare: &[T],
    spread: &[T],
    n: usize,
    standardize: bool,
    out: &mut [T],
    about: &mut [T],
) -> i32 {
    let d = poincare.len();
    if n == 0 || d == 0 || y.is_empty() || !y.len().is_multiple_of(n) {
        return 1;
    }
    let s = y.len() / n;
    let b = (rows.len() / n).max(1);
    if jac.len() != y.len() * d
        || spread.len() != d
        || !rows.len().is_multiple_of(n)
        || out.len() != 4 * s * d * b
        || about.len() != 2 * s
    {
        return 1;
    }
    let least = T::MIN_POSITIVE.to_f64();
    let none = |variance: f64, constant: f64| constant == 1.0 || variance < least;
    let block = (MATRIX / n).clamp(1, b);
    for first in (0..b).step_by(block) {
        let len = block.min(b - first);
        let drawn = if rows.is_empty() {
            rows
        } else {
            &rows[first * n..(first + len) * n]
        };
        let mut counts = crate::alloc::filled(drawn.len(), 0.0f64);
        par::for_each_chunk(&mut counts, n, |a, row| {
            for &i in &drawn[a * n..(a + 1) * n] {
                row[i as usize] += 1.0;
            }
        });
        let wide = |columns: usize| (TASK / n.max(len)).clamp(1, columns);

        let each = ABOUT + drawn.len() / n;
        let mut outputs = crate::alloc::filled(s * each, 0.0f64);
        let per = wide(s);
        par::for_each_chunk(&mut outputs, per * each, |task, to| {
            spread_of(y, s, task * per, drawn, &counts, to);
        });

        let per = wide(s * d);
        par::for_each_chunk(out, per * 4 * b, |task, part| {
            let at = task * per;
            let w = part.len() / (4 * b);
            let mut x = load(jac, s * d, at, w);
            let mut scale = crate::alloc::filled(w, 1.0f64);
            for (scale, own) in scale.iter_mut().zip(x.chunks_exact_mut(n)) {
                *scale = shrink_effects(own);
            }
            let found = moments(&x, n, &counts);
            for (c, part) in part.chunks_exact_mut(4 * b).enumerate() {
                let (k, j) = ((at + c) / d, (at + c) % d);
                let output = &outputs[k * each..(k + 1) * each];
                let ratio = scale[c] / output[0];
                for a in 0..len {
                    let mut mu = found[2 * a * w + c];
                    let mut nu = found[(2 * a + 1) * w + c];
                    let variance = output[if rows.is_empty() { 2 } else { ABOUT + a }];
                    let flat = none(variance, output[1]);
                    let (mut upper, mut lower) = (f64::NAN, f64::NAN);
                    if !flat {
                        // Each division by a scale is a step of its own, because the square of a
                        // scale can vanish.
                        upper = poincare[j].to_f64() * nu / variance / ratio / ratio;
                        lower = spread[j].to_f64() * mu * mu / variance / ratio / ratio;
                    }
                    let mut unit = scale[c];
                    if standardize {
                        let own = if flat { 1.0 } else { variance };
                        mu /= own.sqrt();
                        nu /= own;
                        unit = ratio;
                    }
                    let found = [nu / unit / unit, mu / unit, upper, lower];
                    for (q, v) in found.into_iter().enumerate() {
                        part[q * b + first + a] = T::f(v);
                    }
                }
            }
        });

        let about = about.as_chunks_mut::<2>().0;
        for (to, output) in about.iter_mut().zip(outputs.chunks_exact(each)) {
            let flat = none(output[2], output[1]);
            // JAX on a CPU takes a number below the smallest normal one for 0.
            let mut variance = if output[2] < least { 0.0 } else { output[2] };
            if !standardize {
                variance = variance / output[0] / output[0];
            } else if !flat {
                variance /= output[2];
            }
            to[0] = T::f(variance);
            to[1] = T::f(f64::from(u8::from(flat)));
        }
    }
    0
}
