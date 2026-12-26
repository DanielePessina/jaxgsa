//! Selection and the linear-interpolation quantile of the draws.

use crate::real::Real;

/// Moves the `k`-th smallest value to `xs[k]`, with no larger value before it.
pub fn select<T: Real>(xs: &mut [T], k: usize) {
    let mut lo = 0usize;
    let mut hi = xs.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] < xs[lo] {
            xs.swap(mid, lo);
        }
        if xs[hi] < xs[lo] {
            xs.swap(hi, lo);
        }
        if xs[hi] < xs[mid] {
            xs.swap(hi, mid);
        }
        let pivot = xs[mid];
        let mut i = lo;
        let mut j = hi;
        while i <= j {
            while xs[i] < pivot {
                i += 1;
            }
            while xs[j] > pivot {
                j -= 1;
            }
            if i <= j {
                xs.swap(i, j);
                i += 1;
                if j == 0 {
                    break;
                }
                j -= 1;
            }
        }
        if k <= j {
            hi = j;
        } else if k >= i {
            lo = i;
        } else {
            return;
        }
    }
}

/// The linear-interpolation quantile, NumPy's default. Reorders `xs`.
pub fn quantile<T: Real>(xs: &mut [T], p: T) -> T {
    if xs.is_empty() {
        return T::NAN;
    }
    let at = p * T::usz(xs.len() - 1);
    let k = (at.floor().to_f64() as usize).min(xs.len() - 1);
    select(xs, k);
    let low = xs[k];
    if k + 1 == xs.len() {
        return low;
    }
    let mut next = xs[k + 1];
    for i in k + 2..xs.len() {
        if xs[i] < next {
            next = xs[i];
        }
    }
    let part = at - T::usz(k);
    if part == T::ZERO || next == low || (low == T::NEG_INF && next < T::INF) {
        return low;
    }
    low + part * (next - low)
}
