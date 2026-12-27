//! The DGSM kernel: the mean derivative and the mean squared derivative of each output along each
//! input, the variance of the output, and the two bounds on the total Sobol index, on the sample and
//! on resamples of its rows.

use crate::draws::{cancels, variance_of, Draws};
use crate::par;
use crate::real::Real;

/// Fewest columns per task, because the time to read a column alone is that of its neighbours too.
const LEAST: usize = 8;
/// Numbers per output from the scan.
const ABOUT: usize = 5;

/// The factor of a column with sizes up to `most`: a small power of two if the squares could
/// overflow.
fn scale_of(most: f64) -> f64 {
    if most > f64::VERY_LARGE {
        f64::SCALE_DOWN
    } else {
        1.0
    }
}

/// The means over each resample of the columns `first..first + w` of `a`, `(n, m)`, and then of
/// their squares: `(b, 2 w)`. They are the means of the columns times the factors that it also
/// returns.
fn moments<T: Real>(
    a: &[T],
    m: usize,
    first: usize,
    w: usize,
    draws: &Draws,
) -> (Vec<f64>, Vec<f64>) {
    let read = |scale: &[f64]| {
        draws.means(2 * w, |at, f| {
            for (row, from) in f.chunks_exact_mut(2 * w).zip(a[at * m..].chunks_exact(m)) {
                let (values, squares) = row.split_at_mut(w);
                let from = &from[first..first + w];
                for c in 0..w {
                    values[c] = from[c].to_f64() * scale[c];
                    squares[c] = values[c] * values[c];
                }
            }
        })
    };
    let mut scale = crate::alloc::filled(w, 1.0f64);
    let found = read(&scale);
    // Very large values are rare. They take a second sweep, where none is large any more. An infinite
    // square is NaN in a resample without its row.
    let mut again = false;
    for row in found.chunks_exact(2 * w) {
        for (scale, square) in scale.iter_mut().zip(&row[w..]) {
            if square.is_nan() || scale_of(square.sqrt()) != 1.0 {
                *scale = f64::SCALE_DOWN;
                again = true;
            }
        }
    }
    (if again { read(&scale) } else { found }, scale)
}

/// `y`, `(n, s)`, holds the outputs, and `jac`, `(n, s, d)`, their derivatives. `rows`, `(b, n)`,
/// holds the rows of the resamples. `poincare` and `spread` hold the Poincare constant and the
/// variance of each input. `out`, `(s, d, 4, b)`, receives the mean squared derivative, the mean
/// derivative, the upper bound and the lower bound, for the outputs over their deviation if
/// `standardize`. `variances`, `(s, b)`, receives the variance of the outputs, which is 0 for one
/// that is constant or varies too little for `T`. Its bounds are NaN. Returns 0, or 1 when a size
/// does not match.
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
    variances: &mut [T],
) -> i32 {
    let d = poincare.len();
    if n == 0 || d == 0 || y.is_empty() || !y.len().is_multiple_of(n) {
        return 1;
    }
    let s = y.len() / n;
    let b = rows.len() / n;
    if b == 0
        || !rows.len().is_multiple_of(n)
        || jac.len() != y.len() * d
        || spread.len() != d
        || out.len() != 4 * s * d * b
        || variances.len() != s * b
    {
        return 1;
    }
    let mut about = crate::alloc::filled(s * ABOUT, T::ZERO);
    let mut finite = crate::alloc::filled(n, 0u8);
    if crate::scan::scan(y, n, &mut finite, &mut about) != 0 {
        return 1;
    }
    // Per output, its factor, a value near its mean, and whether it is constant.
    let outputs: Vec<(f64, f64, bool)> =
        crate::alloc::collected(about.as_chunks::<ABOUT>().0.iter().map(|about| {
            let [low, high, mean, nans, most] = about.map(|v| v.to_f64());
            let near = if mean.is_finite() {
                mean
            } else {
                low / 2.0 + high / 2.0
            };
            (scale_of(most), near, low == high && nans == 0.0)
        }));
    for (first, draws) in Draws::blocks(rows, n) {
        let len = draws.len();
        // Per output and resample, the variance. One that is constant or below the smallest normal
        // number has none, as in JAX on a CPU.
        let mut spreads = crate::alloc::filled(s * len, 0.0f64);
        let wide = draws.per_task(s);
        par::for_each_chunk(&mut spreads, wide * len, |task, part| {
            let (start, w) = (task * wide, part.len() / len);
            let outputs = &outputs[start..start + w];
            let value = |i: usize, c: usize| {
                let (scale, near, _) = outputs[c];
                y[i * s + start + c].to_f64() * scale - near * scale
            };
            let found = draws.means(2 * w, |at, f| {
                for (row, from) in f.chunks_exact_mut(2 * w).zip(y[at * s..].chunks_exact(s)) {
                    let (values, squares) = row.split_at_mut(w);
                    let from = &from[start..start + w];
                    for c in 0..w {
                        let (scale, near, _) = outputs[c];
                        values[c] = from[c].to_f64() * scale - near * scale;
                        squares[c] = values[c] * values[c];
                    }
                }
            });
            for (c, part) in part.chunks_exact_mut(len).enumerate() {
                if outputs[c].2 {
                    continue;
                }
                for (at, out) in part.iter_mut().enumerate() {
                    let mean = found[2 * at * w + c];
                    let mut variance = found[(2 * at + 1) * w + c] - mean * mean;
                    if cancels(mean, variance) {
                        let rows = draws.rows_of(at).iter();
                        variance = variance_of(rows.map(|&i| value(i as usize, c)));
                    }
                    *out = if variance < T::MIN_POSITIVE.to_f64() {
                        0.0
                    } else {
                        variance
                    };
                }
            }
        });

        let wide = draws.per_task(s * d).max(LEAST);
        par::for_each_chunk(out, wide * 4 * b, |task, part| {
            let at = task * wide;
            let w = part.len() / (4 * b);
            let (found, scale) = moments(jac, s * d, at, w, &draws);
            for (c, part) in part.chunks_exact_mut(4 * b).enumerate() {
                let (k, j) = ((at + c) / d, (at + c) % d);
                let ratio = scale[c] / outputs[k].0;
                for a in 0..len {
                    let mut mu = found[2 * a * w + c];
                    let mut nu = found[(2 * a + 1) * w + c];
                    let variance = spreads[k * len + a];
                    let (mut upper, mut lower) = (f64::NAN, f64::NAN);
                    if variance != 0.0 {
                        // Each division by a scale is a step of its own, because the square of a
                        // scale can vanish.
                        upper = poincare[j].to_f64() * nu / variance / ratio / ratio;
                        lower = spread[j].to_f64() * mu * mu / variance / ratio / ratio;
                    }
                    let mut unit = scale[c];
                    if standardize {
                        let own = if variance == 0.0 { 1.0 } else { variance };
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

        for (k, to) in variances.chunks_exact_mut(b).enumerate() {
            let own = &spreads[k * len..][..len];
            for (to, v) in to[first..first + len].iter_mut().zip(own) {
                *to = T::f(if standardize && *v > 0.0 {
                    1.0
                } else {
                    v / outputs[k].0 / outputs[k].0
                });
            }
        }
    }
    0
}
