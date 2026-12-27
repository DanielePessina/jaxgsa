//! Means of columns over resamples of the rows, or over the rows themselves.

use crate::blas::{multiply, NO_TRANS};
use crate::par;

/// Most values in one count matrix (64 MB).
const MATRIX: usize = 8388608;
/// Rows of one matrix product, and rows added up before they join the total.
const ROWS: usize = 256;
/// Values per task.
const TASK: usize = 2097152;
/// Columns that make a matrix product and the read of a part of each row efficient.
const FULL: usize = 256;
/// Values of the columns that are written, then added up, while they are in the cache.
const NEAR: usize = 4096;
/// Fewest values and most tasks for the sample itself, where each task has sums of its own.
const PART: usize = 131072;
const PARTS: usize = 16;

/// Some resamples of `n` rows.
pub struct Draws<'a> {
    rows: &'a [i32],
    n: usize,
    /// How often each resample has each row. Empty if the only resample is the rows themselves.
    counts: Vec<f64>,
}

impl<'a> Draws<'a> {
    /// `rows`, `(b, n)`, holds the rows of the resamples. Gives them in blocks, each with the number
    /// of its first resample.
    pub fn blocks(rows: &'a [i32], n: usize) -> impl Iterator<Item = (usize, Self)> {
        let most = (MATRIX / n).max(1);
        rows.chunks(most * n)
            .enumerate()
            .map(move |(at, rows)| (at * most, Self::new(rows, n)))
    }

    fn new(rows: &'a [i32], n: usize) -> Self {
        let mut counts = Vec::new();
        if rows.len() != n || !rows.iter().enumerate().all(|(i, &r)| i == r as usize) {
            counts = crate::alloc::filled(rows.len(), 0.0f64);
            par::for_each_chunk(&mut counts, n, |at, counts| {
                for &i in &rows[at * n..][..n] {
                    counts[i as usize] += 1.0;
                }
            });
        }
        Self { rows, n, counts }
    }

    /// The number of resamples.
    pub fn len(&self) -> usize {
        self.rows.len() / self.n
    }

    /// The rows of one resample.
    pub fn rows_of(&self, resample: usize) -> &[i32] {
        &self.rows[resample * self.n..][..self.n]
    }

    /// How many of `columns` columns go into one task. It depends on the sizes only. The sample
    /// itself has one task, and [`Self::means`] splits its rows.
    pub fn per_task(&self, columns: usize) -> usize {
        if self.counts.is_empty() {
            return columns.max(1);
        }
        let least = (columns / 8).clamp(1, FULL);
        (TASK / self.n.max(self.len())).clamp(least, 4 * FULL)
    }

    /// The means of `w` columns, `(len, w)`. `fill` gets the number of a row and writes the columns
    /// of the rows from there on, `(rows, w)`.
    pub fn means(&self, w: usize, fill: impl Fn(usize, &mut [f64]) + Send + Sync) -> Vec<f64> {
        let (n, b, share) = (self.n, self.len(), 1.0 / self.n as f64);
        let mut out = crate::alloc::filled(b * w, 0.0f64);
        if !self.counts.is_empty() {
            let mut f = crate::alloc::filled(ROWS.min(n) * w, 0.0f64);
            for first in (0..n).step_by(ROWS) {
                let rows = ROWS.min(n - first);
                fill(first, &mut f[..rows * w]);
                let counts = &self.counts[first..];
                multiply(
                    NO_TRANS, NO_TRANS, b, w, rows, share, counts, n, &f, w, 1.0, &mut out, w,
                );
            }
            return out;
        }
        let per = (PART / w).max(n.div_ceil(PARTS));
        let mut parts = crate::alloc::filled(n.div_ceil(per) * w, 0.0f64);
        par::for_each_chunk(&mut parts, w, |part, sum| {
            let step = (NEAR / w).clamp(1, ROWS);
            let mut f = crate::alloc::filled(step.min(n) * w, 0.0f64);
            let mut run = crate::alloc::filled(w, 0.0f64);
            let end = n.min((part + 1) * per);
            for start in (part * per..end).step_by(ROWS) {
                run.fill(0.0);
                let end = end.min(start + ROWS);
                for first in (start..end).step_by(step) {
                    let f = &mut f[..step.min(end - first) * w];
                    fill(first, f);
                    for row in f.chunks_exact(w) {
                        for (run, v) in run.iter_mut().zip(row) {
                            *run += v;
                        }
                    }
                }
                for (sum, run) in sum.iter_mut().zip(&run) {
                    *sum += run * share;
                }
            }
        });
        for part in parts.chunks_exact(w) {
            for (out, part) in out.iter_mut().zip(part) {
                *out += part;
            }
        }
        out
    }
}

/// Whether a mean square less the square of a mean, `variance`, has lost digits.
pub fn cancels(mean: f64, variance: f64) -> bool {
    mean * mean > 100.0 * variance
}

/// The variance of some values, from two passes over them. It is 0 exactly when they are all equal.
pub fn variance_of(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let first = values.clone().next().unwrap_or(f64::NAN);
    if values.clone().all(|v| v == first) {
        return 0.0;
    }
    let values = values.map(|v| v - first);
    let count = values.clone().count() as f64;
    let mean = values.clone().sum::<f64>() / count;
    values.map(|v| (v - mean) * (v - mean)).sum::<f64>() / count
}
