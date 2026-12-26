//! Intervals from the draws of every index.

use crate::par;
use crate::quant::quantile;
use crate::real::Real;

/// The mean and the sample standard deviation of `x`, each NaN when `x` is too short for it.
fn mean_and_deviation<T: Real>(x: &[T]) -> (T, T) {
    let n = x.len();
    if n == 0 {
        return (T::NAN, T::NAN);
    }
    let mut sum = T::ZERO;
    for v in x {
        sum = sum + *v;
    }
    let n_t = T::usz(n);
    let mean = sum / n_t;
    let mut shift = T::ZERO;
    let mut square = T::ZERO;
    for v in x {
        let e = *v - mean;
        shift = shift + e;
        square = square + e * e;
    }
    let left = square - shift * shift / n_t;
    let deviation = if n > 1 {
        (left.max_num(T::ZERO) / T::usz(n - 1)).sqrt()
    } else {
        T::NAN
    };
    (mean, deviation)
}

/// Summarizes the draws of each index without their NaNs. `draws` is `(r, q)`. `out`, `(q, 4)`,
/// receives the quantiles `tail` and `1 - tail`, or with `normal` the standard deviation of the
/// draws in both places, then their mean and the number of NaNs, which is 0 when every draw is NaN.
pub fn intervals<T: Real>(draws: &[T], r: usize, tail: T, normal: bool, out: &mut [T]) -> i32 {
    if r == 0 || !draws.len().is_multiple_of(r) {
        return 1;
    }
    let q = draws.len() / r;
    if out.len() != 4 * q {
        return 1;
    }
    let per = (16384 / r).max(1);
    par::for_each_chunk(out, 4 * per, |t, part| {
        let w = part.len() / 4;
        let mut own = crate::alloc::filled(r, T::ZERO);
        for j in 0..w {
            let col = t * per + j;
            let mut kept = 0usize;
            for i in 0..r {
                let v = draws[i * q + col];
                if !v.is_nan() {
                    own[kept] = v;
                    kept += 1;
                }
            }
            let (mean, deviation) = mean_and_deviation(&own[..kept]);
            part[4 * j + 2] = mean;
            part[4 * j + 3] = if kept > 0 { T::usz(r - kept) } else { T::ZERO };
            if normal {
                part[4 * j] = deviation;
                part[4 * j + 1] = deviation;
            } else {
                part[4 * j] = quantile(&mut own[..kept], tail);
                part[4 * j + 1] = quantile(&mut own[..kept], T::ONE - tail);
            }
        }
    });
    0
}
