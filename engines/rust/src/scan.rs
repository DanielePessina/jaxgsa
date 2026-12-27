//! What every method asks about its outputs first: which rows are finite, and which columns vary.

use crate::par;
use crate::real::Real;

/// Numbers per column, in the order of `out` in [`scan`].
const ABOUT: usize = 5;
/// Rows added up before they join the total, so that long sums keep their digits.
const RUN: usize = 256;
/// Arrays with fewer columns are read column by column, as a loop over a few of them is slow.
const NARROW: usize = 8;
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

#[inline(always)]
fn add<T: Real>(v: T, low: &mut T, high: &mut T, sum: &mut T) {
    *low = if v < *low { v } else { *low };
    *high = if v > *high { v } else { *high };
    *sum = *sum + v;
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
    for y in y.chunks(RUN * m) {
        run.fill(T::ZERO);
        if m < NARROW {
            for s in 0..m {
                let (mut low, mut high, mut sum) = (e.low[s], e.high[s], T::ZERO);
                for &v in y[s..].iter().step_by(m) {
                    add(v, &mut low, &mut high, &mut sum);
                }
                (e.low[s], e.high[s], run[s]) = (low, high, sum);
            }
        } else {
            for x in y.chunks_exact(m) {
                let range = e.low.iter_mut().zip(&mut e.high);
                for ((&v, (low, high)), run) in x.iter().zip(range).zip(&mut run) {
                    add(v, low, high, run);
                }
            }
        }
        for (sum, run) in e.sum.iter_mut().zip(&run) {
            *sum = *sum + *run;
        }
    }
    // Values with a finite sum are finite.
    if e.sum.iter().all(|sum| sum.is_finite()) {
        for (most, (low, high)) in e.most.iter_mut().zip(e.low.iter().zip(&e.high)) {
            *most = low.abs().max_num(high.abs());
        }
        return e;
    }
    for (i, x) in y.chunks_exact(m).enumerate() {
        if !x.iter().all(|v| v.is_finite()) {
            e.bad.push(first + i);
        }
        for ((v, most), nans) in x.iter().zip(&mut e.most).zip(&mut e.nans) {
            if v.is_nan() {
                *nans = *nans + T::ONE;
            } else if v.is_finite() {
                *most = most.max_num(v.abs());
            }
        }
    }
    e
}

/// Per column, the sum of `y - mean` and then, from place `m` on, the sum of its square.
fn spread_of<T: Real>(y: &[T], m: usize, mean: &[T]) -> Vec<T> {
    let mut sum = crate::alloc::filled(2 * m, T::ZERO);
    let mut run = crate::alloc::filled(2 * m, T::ZERO);
    for y in y.chunks(RUN * m) {
        run.fill(T::ZERO);
        let (shifts, squares) = run.split_at_mut(m);
        for x in y.chunks_exact(m) {
            let sums = shifts.iter_mut().zip(&mut *squares);
            for ((&v, &mean), (shift, square)) in x.iter().zip(mean).zip(sums) {
                let e = v - mean;
                *shift = *shift + e;
                *square = *square + e * e;
            }
        }
        for (sum, run) in sum.iter_mut().zip(&run) {
            *sum = *sum + *run;
        }
    }
    sum
}

/// The parts of the rows of `y`, `(n, m)`, in batches: the first row of each.
fn batches(n: usize, m: usize) -> impl Iterator<Item = Vec<usize>> {
    let per = (SCAN / m).max(1);
    let batch = (HELD / (5 * m * size_of::<f64>())).max(LEAST);
    (0..n)
        .step_by(per * batch)
        .map(move |at| (at..n).step_by(per).take(batch).collect())
}

/// The rows of the part that starts at row `at`.
fn part<T>(y: &[T], m: usize, at: usize) -> &[T] {
    &y[at * m..][..(SCAN / m).max(1).min(y.len() / m - at) * m]
}

/// Marks the finite rows of `y`, `(n, m)`, in `ok`. `out`, `(m, 5)`, receives for each column the
/// lowest and the highest value, the mean, the number of NaN and the largest finite size.
pub fn scan<T: Real>(y: &[T], n: usize, ok: &mut [u8], out: &mut [T]) -> i32 {
    if n == 0 || y.is_empty() || !y.len().is_multiple_of(n) || ok.len() != n {
        return 1;
    }
    let m = y.len() / n;
    if out.len() != ABOUT * m {
        return 1;
    }
    ok.fill(1);
    let out = out.as_chunks_mut::<ABOUT>().0;
    out.fill([T::INF, T::NEG_INF, T::ZERO, T::ZERO, T::ZERO]);
    for starts in batches(n, m) {
        let parts = par::map(&starts, |&at| extent_of(part(y, m, at), m, at));
        for part in &parts {
            for (s, about) in out.iter_mut().enumerate() {
                about[0] = about[0].min_num(part.low[s]);
                about[1] = about[1].max_num(part.high[s]);
                about[2] = about[2] + part.sum[s] / T::usz(n);
                about[3] = about[3] + part.nans[s];
                about[4] = about[4].max_num(part.most[s]);
            }
        }
        for &i in parts.iter().flat_map(|part| &part.bad) {
            ok[i] = 0;
        }
    }
    0
}

/// `out`, `(m, 2)`, receives for each column of `y`, `(n, m)`, the variance about `mean`, its mean
/// as `scan` rounded it, and the variance.
pub fn spread<T: Real>(y: &[T], n: usize, mean: &[T], out: &mut [T]) -> i32 {
    let m = mean.len();
    if n == 0 || m == 0 || y.len() != n * m || out.len() != 2 * m {
        return 1;
    }
    let out = out.as_chunks_mut::<2>().0;
    out.fill([T::ZERO; 2]);
    for starts in batches(n, m) {
        let parts = par::map(&starts, |&at| spread_of(part(y, m, at), m, mean));
        for part in &parts {
            for (s, about) in out.iter_mut().enumerate() {
                about[0] = about[0] + part[m + s] / T::usz(n);
                about[1] = about[1] + part[s] / T::usz(n);
            }
        }
    }
    for about in out {
        about[1] = about[0] - about[1] * about[1];
    }
    0
}
