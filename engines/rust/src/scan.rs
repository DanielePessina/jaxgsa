//! What every method asks about its outputs first: which rows are finite, and which columns vary.

use crate::par;
use crate::real::Real;

/// Numbers per column, in the order of `out` in [`scan`].
const ABOUT: usize = 6;
/// Rows added up before they join the total, so that long sums keep their digits.
const RUN: usize = 256;
/// Values per task. The split depends on the data only.
const SCAN: usize = 131072;
/// Bytes of part results held at once. Parts run in batches, so the column data does not grow with
/// the rows (the list of non-finite rows still does).
const HELD: usize = 32 << 20;
/// Smallest batch, so that very wide outputs still run in parallel.
const LEAST: usize = 8;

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

/// Joins the next `parts`, in row order, to the totals in `mean`, `ok` and `out`.
fn add_extents<T: Real>(
    parts: &[Extent<T>],
    n: T,
    mean: &mut [T],
    ok: &mut [u8],
    out: &mut [[T; ABOUT]],
) {
    for (s, about) in out.iter_mut().enumerate() {
        for part in parts {
            about[0] = about[0].min_num(part.low[s]);
            about[1] = about[1].max_num(part.high[s]);
            about[4] = about[4] + part.nans[s];
            about[5] = about[5].max_num(part.most[s]);
            mean[s] = mean[s] + part.sum[s] / n;
        }
    }
    for &i in parts.iter().flat_map(|part| &part.bad) {
        ok[i] = 0;
    }
}

/// Joins the next `parts`, in row order: the mean square to place 2 of `out`, the shift to place 3.
fn add_spreads<T: Real>(parts: &[Vec<T>], n: T, out: &mut [[T; ABOUT]]) {
    let m = out.len();
    for (s, about) in out.iter_mut().enumerate() {
        for part in parts {
            about[2] = about[2] + part[m + s] / n;
            about[3] = about[3] + part[s] / n;
        }
    }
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
    let part_bytes = 5 * m * size_of::<T>();
    let batch = (HELD / part_bytes).max(LEAST);
    let rows_of = |a: usize| &y[a * m..(a + per).min(n) * m];
    let n_t = T::usz(n);

    ok.fill(1);
    let out = out.as_chunks_mut::<ABOUT>().0;
    out.fill([T::INF, T::NEG_INF, T::ZERO, T::ZERO, T::ZERO, T::ZERO]);
    let mut mean = crate::alloc::filled(m, T::ZERO);
    for some in starts.chunks(batch) {
        let parts = par::map(some, |&a| extent_of(rows_of(a), m, a));
        add_extents(&parts, n_t, &mut mean, ok, out);
    }
    for some in starts.chunks(batch) {
        let parts = par::map(some, |&a| spread_of(rows_of(a), m, &mean));
        add_spreads(&parts, n_t, out);
    }
    for about in out {
        let shift = about[3];
        about[3] = about[2] - shift * shift;
    }
    0
}
