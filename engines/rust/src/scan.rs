//! What every method asks about its outputs first: which rows are finite, and which columns vary.

use crate::par;
use crate::real::Real;

/// Numbers per column, in the order of `out` in [`scan`].
const ABOUT: usize = 6;
/// Rows added up before they join the total, so that long sums keep their digits.
const RUN: usize = 256;
/// Values per task. The split depends on the data only.
const SCAN: usize = 131072;

struct Extent<T> {
    low: Vec<T>,
    high: Vec<T>,
    most: Vec<T>,
    nans: Vec<T>,
    sum: Vec<T>,
    bad: Vec<usize>,
}

fn extent_of<T: Real>(y: &[T], m: usize, first: usize) -> Extent<T> {
    let mut e = Extent {
        low: crate::alloc::filled(m, T::INF),
        high: crate::alloc::filled(m, T::NEG_INF),
        most: crate::alloc::filled(m, T::ZERO),
        nans: crate::alloc::filled(m, T::ZERO),
        sum: crate::alloc::filled(m, T::ZERO),
        bad: Vec::new(),
    };
    let mut run = crate::alloc::filled(m, T::ZERO);
    let rows = y.len() / m;
    for i in 0..rows {
        let x = &y[i * m..(i + 1) * m];
        for s in 0..m {
            let v = x[s];
            let size = v.abs();
            if v < e.low[s] {
                e.low[s] = v;
            }
            if v > e.high[s] {
                e.high[s] = v;
            }
            if size > e.most[s] && size < T::INF {
                e.most[s] = size;
            }
            run[s] = run[s] + v;
        }
        // A row with a NaN or an infinite value is not finite.
        if !x.iter().all(|v| v.is_finite()) {
            e.bad.push(first + i);
            for s in 0..m {
                if x[s].is_nan() {
                    e.nans[s] = e.nans[s] + T::ONE;
                }
            }
        }
        if (i + 1) % RUN == 0 || i + 1 == rows {
            for s in 0..m {
                e.sum[s] = e.sum[s] + run[s];
                run[s] = T::ZERO;
            }
        }
    }
    e
}

/// Per column, the sum of `y - mean` and then, from place `m` on, the sum of its square.
fn spread_of<T: Real>(y: &[T], m: usize, mean: &[T]) -> Vec<T> {
    let mut sum = crate::alloc::filled(2 * m, T::ZERO);
    let mut run = crate::alloc::filled(2 * m, T::ZERO);
    let rows = y.len() / m;
    for i in 0..rows {
        let x = &y[i * m..(i + 1) * m];
        for s in 0..m {
            let e = x[s] - mean[s];
            run[s] = run[s] + e;
            run[m + s] = run[m + s] + e * e;
        }
        if (i + 1) % RUN == 0 || i + 1 == rows {
            for s in 0..2 * m {
                sum[s] = sum[s] + run[s];
                run[s] = T::ZERO;
            }
        }
    }
    sum
}

/// Marks the finite rows of `y`, `(n, m)`, in `ok` and describes each column in `out`, `(m, 6)`.
pub fn scan<T: Real>(y: &[T], n: usize, ok: &mut [u8], out: &mut [T]) -> i32 {
    if n == 0 || y.is_empty() || !y.len().is_multiple_of(n) || ok.len() != n {
        return 1;
    }
    let m = y.len() / n;
    if out.len() != ABOUT * m {
        return 1;
    }
    let per = (SCAN / m).max(1);
    let mut starts = Vec::new();
    let mut at = 0;
    while at < n {
        starts.push(at);
        at += per;
    }
    ok.fill(1);
    let n_t = T::usz(n);
    let parts = par::map(&starts, |&a| {
        let end = (a + per).min(n);
        extent_of(&y[a * m..end * m], m, a)
    });
    let mut mean = crate::alloc::filled(m, T::ZERO);
    for s in 0..m {
        let mut low = T::INF;
        let mut high = T::NEG_INF;
        let mut most = T::ZERO;
        let mut nans = T::ZERO;
        for part in &parts {
            low = low.min_num(part.low[s]);
            high = high.max_num(part.high[s]);
            most = most.max_num(part.most[s]);
            nans = nans + part.nans[s];
            mean[s] = mean[s] + part.sum[s] / n_t;
        }
        out[ABOUT * s] = low;
        out[ABOUT * s + 1] = high;
        out[ABOUT * s + 4] = nans;
        out[ABOUT * s + 5] = most;
    }
    for part in &parts {
        for &i in &part.bad {
            ok[i] = 0;
        }
    }
    let sums = par::map(&starts, |&a| {
        let end = (a + per).min(n);
        spread_of(&y[a * m..end * m], m, &mean)
    });
    for s in 0..m {
        let mut shift = T::ZERO;
        let mut square = T::ZERO;
        for part in &sums {
            shift = shift + part[s] / n_t;
            square = square + part[m + s] / n_t;
        }
        out[ABOUT * s + 2] = square;
        out[ABOUT * s + 3] = square - shift * shift;
    }
    0
}
