//! Sobol indices of a Saltelli design: Sobol'-Mauntz first order, Jansen total order and
//! Saltelli second order, the `saltelli-jansen` scheme of jaxgsa.

use crate::design::{centres, is_constant, mean_of, sums, Design};
use crate::real::Real;

/// Turns the accumulators into S1 `(d, st)`, ST `(d, st)` and, for a second-order design, the
/// symmetric S2 `(d, d, st)` with a NaN diagonal. A slice whose A and B outputs are constant,
/// that holds a non-finite output, or whose variance is below the normal numbers, is NaN.
fn finish<T: Real>(y: &[T], g: Design, acc: &[T], out: &mut [T]) {
    let d = g.d;
    let st = g.st;
    let n = T::usz(g.n);
    for s in 0..st {
        let sa = acc[s];
        let sb = acc[st + s];
        let m = mean_of(acc, g, s);
        let pm = (sa + sb) / (T::f(2.0) * n);
        let v = acc[2 * st + s] / (T::f(2.0) * n) - pm * pm;
        // A constant slice leaves only rounding here, so the exact scan runs for tiny values only.
        let tiny = v <= T::TINY_POINT * y[s] * y[s];
        let inv = if m.is_finite() && v >= T::MIN_POSITIVE && !(tiny && is_constant(y, g, s)) {
            T::ONE / v
        } else {
            T::NAN
        };
        for j in 0..d {
            out[j * st + s] = (acc[(4 + d + j) * st + s] - m * acc[(4 + j) * st + s]) / n * inv;
            out[(d + j) * st + s] = T::f(0.5) * acc[(4 + 2 * d + j) * st + s] / n * inv;
        }
        if g.second {
            let cov = (acc[3 * st + s] - m * (sa + sb)) / n + m * m;
            let mut p = 4 + 4 * d;
            for j in 0..d {
                out[(2 * d + j * d + j) * st + s] = T::NAN;
                let mut k = j + 1;
                while k < d {
                    // AB_j sums to A plus its difference row; BA_j has its own row.
                    let edge = T::f(2.0) * sa
                        + acc[(4 + j) * st + s]
                        + acc[(4 + k) * st + s]
                        + acc[(4 + 3 * d + j) * st + s]
                        + acc[(4 + 3 * d + k) * st + s];
                    let both = (acc[p * st + s] - m * edge) / (T::f(2.0) * n) + m * m;
                    let v2 = (both - cov) * inv - out[j * st + s] - out[k * st + s];
                    out[(2 * d + j * d + k) * st + s] = v2;
                    out[(2 * d + k * d + j) * st + s] = v2;
                    p += 1;
                    k += 1;
                }
            }
        }
    }
}

/// Point estimates. `out` holds S1, ST and, when `second`, S2.
pub fn point<T: Real>(y: &[T], n: usize, d: usize, st: usize, second: bool, out: &mut [T]) -> i32 {
    let g = Design { n, d, st, second };
    let want = (2 * d + if g.second { d * d } else { 0 }) * st;
    if !g.valid(y.len()) || out.len() != want {
        return 1;
    }
    let c = centres(y, g);
    let acc = sums(y, g, &c);
    finish(y, g, &acc, out);
    0
}
