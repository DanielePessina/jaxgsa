//! The DGSM kernel: the mean derivative and the mean squared derivative of each output along each
//! input, the variance of the output, and the two bounds on the total Sobol index, on resamples of
//! the rows.

use crate::blas::{multiply, NO_TRANS};
use crate::par;
use crate::real::Real;
use crate::rows::{sum_of, sum_squares};

/// Values per task.
const TASK: usize = 262144;
/// Fewest columns per task, because the time to read a column alone is that of its neighbours too.
const LEAST: usize = 8;
/// Rows of one matrix product.
const ROWS: usize = 256;
/// A resample variance below this share of the mean square it comes from has lost digits to the
/// subtraction.
const CANCELLED: f64 = 1e-2;
/// Most values in one count matrix (64 MB).
const MATRIX: usize = 8388608;
/// Numbers per output before its variances: the scale, and 1 if it is constant.
const ABOUT: usize = 2;

/// Raises `most` to the largest finite size of the values next to it.
#[inline(always)]
fn raise(most: &mut f64, v: f64) {
    let size = v.abs();
    if size > *most && size < f64::INFINITY {
        *most = size;
    }
}

/// Whether the squares of values up to `most` could overflow. Such a column is multiplied by
/// `SCALE_DOWN`, a small power of two.
fn is_large(most: f64) -> bool {
    most > <f64 as Real>::VERY_LARGE
}

/// Copies the columns of `a`, `(n, m)`, from `first` on, into `(n, w)`. Also returns the factor of
/// each.
fn load<T: Real>(a: &[T], m: usize, first: usize, w: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = crate::alloc::filled(a.len() / m * w, 0.0f64);
    let mut most = crate::alloc::filled(w, 0.0f64);
    for (to, from) in x.chunks_exact_mut(w).zip(a.chunks_exact(m)) {
        for ((to, v), most) in to.iter_mut().zip(&from[first..first + w]).zip(&mut most) {
            *to = v.to_f64();
            raise(most, *to);
        }
    }
    let scale: Vec<f64> =
        crate::alloc::collected(
            most.iter()
                .map(|v| if is_large(*v) { f64::SCALE_DOWN } else { 1.0 }),
        );
    if scale.iter().any(|v| *v != 1.0) {
        for row in x.chunks_exact_mut(w) {
            for (v, scale) in row.iter_mut().zip(&scale) {
                *v *= scale;
            }
        }
    }
    (x, scale)
}

/// Subtracts the mean of each column of `x`, `(n, w)`.
fn centre(x: &mut [f64], w: usize) {
    let share = w as f64 / x.len() as f64;
    let mut mean = crate::alloc::filled(w, 0.0f64);
    for row in x.chunks_exact(w) {
        for (mean, v) in mean.iter_mut().zip(row) {
            *mean += v * share;
        }
    }
    for row in x.chunks_exact_mut(w) {
        for (v, mean) in row.iter_mut().zip(&mean) {
            *v -= mean;
        }
    }
}

/// The means of the columns of `a`, `(n, m)`, from `first` on, and then of their squares, for each
/// resample in `counts`, `(b, n)`: `(b, 2 w)`. They are the means of the columns times the factors
/// that it also returns.
fn moments<T: Real>(
    a: &[T],
    m: usize,
    first: usize,
    w: usize,
    counts: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = a.len() / m;
    let b = counts.len() / n;
    let share = 1.0 / n as f64;
    let mut scale = crate::alloc::filled(w, 1.0f64);
    let mut f = crate::alloc::filled(2 * w * ROWS.min(n), 0.0f64);
    loop {
        let mut most = crate::alloc::filled(w, 0.0f64);
        let mut out = crate::alloc::filled(2 * w * b, 0.0f64);
        for (at, a) in a.chunks(ROWS * m).enumerate() {
            for (to, from) in f.chunks_exact_mut(2 * w).zip(a.chunks_exact(m)) {
                let (values, squares) = to.split_at_mut(w);
                let from = &from[first..first + w];
                for c in 0..w {
                    let v = from[c].to_f64() * scale[c];
                    values[c] = v;
                    squares[c] = v * v;
                    raise(&mut most[c], v);
                }
            }
            multiply(
                NO_TRANS,
                NO_TRANS,
                b,
                2 * w,
                a.len() / m,
                share,
                &counts[at * ROWS..],
                n,
                &f,
                2 * w,
                1.0,
                &mut out,
                2 * w,
            );
        }
        // Very large values are rare. They take a second sweep, where none is large any more.
        if !most.iter().any(|v| is_large(*v)) {
            return (out, scale);
        }
        for (scale, most) in scale.iter_mut().zip(&most) {
            if is_large(*most) {
                *scale = f64::SCALE_DOWN;
            }
        }
    }
}

/// The variance of the values of column `c` of `x`, `(n, w)`, that a resample drew. It is 0 if they
/// are all equal.
fn variance_of(x: &[f64], w: usize, c: usize, drawn: &[i32]) -> f64 {
    let mut own = crate::alloc::filled(drawn.len(), 0.0f64);
    for (to, &i) in own.iter_mut().zip(drawn) {
        *to = x[i as usize * w + c] - x[drawn[0] as usize * w + c];
    }
    let mean = sum_of(&own) / own.len() as f64;
    sum_squares(&own, mean) / own.len() as f64
}

/// Writes the numbers of the outputs from `first` on, `ABOUT + b` for each. A variance below
/// `least`, and every variance of a constant output, is 0.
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
    let (mut x, scale) = load(y, s, first, w);
    let constant: Vec<bool> = crate::alloc::collected(
        (0..w).map(|c| (0..n).all(|i| y[i * s + first + c] == y[first + c])),
    );
    // The mean rounds. The second pass removes that error.
    centre(&mut x, w);
    centre(&mut x, w);
    let (found, _) = moments(&x, w, 0, w, counts);
    for (c, to) in to.chunks_exact_mut(ABOUT + b).enumerate() {
        to[0] = scale[c];
        to[1] = f64::from(u8::from(constant[c]));
        for a in 0..b {
            let (shift, square) = (found[2 * a * w + c], found[(2 * a + 1) * w + c]);
            let mut variance = square - shift * shift;
            if variance < CANCELLED * square && !constant[c] {
                variance = variance_of(&x, w, c, &drawn[a * n..(a + 1) * n]);
            }
            // JAX on a CPU takes a number below the smallest normal one for 0.
            let none = constant[c] || variance < T::MIN_POSITIVE.to_f64();
            to[ABOUT + a] = if none { 0.0 } else { variance };
        }
    }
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
    let block = (MATRIX / n).clamp(1, b);
    for first in (0..b).step_by(block) {
        let len = block.min(b - first);
        let drawn = &rows[first * n..(first + len) * n];
        let mut counts = crate::alloc::filled(len * n, 0.0f64);
        par::for_each_chunk(&mut counts, n, |a, row| {
            for &i in &drawn[a * n..(a + 1) * n] {
                row[i as usize] += 1.0;
            }
        });
        let wide = |columns: usize| (TASK / n.max(len)).max(LEAST).min(columns);

        let each = ABOUT + len;
        let mut outputs = crate::alloc::filled(s * each, 0.0f64);
        let per = wide(s);
        par::for_each_chunk(&mut outputs, per * each, |task, to| {
            spread_of(y, s, task * per, drawn, &counts, to);
        });

        let per = wide(s * d);
        par::for_each_chunk(out, per * 4 * b, |task, part| {
            let at = task * per;
            let w = part.len() / (4 * b);
            let (found, scale) = moments(jac, s * d, at, w, &counts);
            for (c, part) in part.chunks_exact_mut(4 * b).enumerate() {
                let (k, j) = ((at + c) / d, (at + c) % d);
                let output = &outputs[k * each..(k + 1) * each];
                let ratio = scale[c] / output[0];
                for a in 0..len {
                    let mut mu = found[2 * a * w + c];
                    let mut nu = found[(2 * a + 1) * w + c];
                    let variance = output[ABOUT + a];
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

        for (to, output) in variances
            .chunks_exact_mut(b)
            .zip(outputs.chunks_exact(each))
        {
            for (to, v) in to[first..first + len].iter_mut().zip(&output[ABOUT..]) {
                *to = T::f(if standardize && *v != 0.0 {
                    1.0
                } else {
                    v / output[0] / output[0]
                });
            }
        }
    }
    0
}
