//! The Kucherenko kernel: the closed and the total indices from the blocks of a conditional design,
//! on the sample and on resamples of its base points.
//!
//! A block that keeps some inputs of the joint sample gives the closed index of these inputs, by the
//! covariance with the joint sample, and the total index of the others, by the squared change.

use crate::blas::{multiply, NO_TRANS};
use crate::par;

/// Outputs of one block, or resamples of them, per task.
const TASK: usize = 65536;
/// Most values in the count matrix (64 MB).
const MATRIX: usize = 8388608;
/// `mean(ab) - mean(a) mean(b)` loses digits when the products are large against the variance. It is
/// used where no squared distance from the mean is above this many variances.
const ONE_PASS: f64 = 1e4;

/// The blocks of a design, less the mean of each output over the first block.
struct Design<'a> {
    y: &'a [f64],
    n: usize,
    s: usize,
    mean: Vec<f64>,
}

impl Design<'_> {
    /// Output `k` at base point `i` of a block.
    fn value(&self, block: usize, i: i32, k: usize) -> f64 {
        self.y[(block * self.n + i as usize) * self.s + k] - self.mean[k]
    }

    /// The outputs `k..k + w` at base point `i` of a block, with their means still in them.
    fn row(&self, block: usize, i: usize, k: usize, w: usize) -> &[f64] {
        &self.y[(block * self.n + i) * self.s + k..][..w]
    }

    /// The variance of output `k` over the base points `rows` of the first `joint` blocks. It is 0
    /// exactly when all these values are the same.
    fn variance(&self, joint: usize, k: usize, rows: &[i32]) -> f64 {
        let values = || (0..joint).flat_map(|b| rows.iter().map(move |&i| self.value(b, i, k)));
        let first = self.value(0, rows[0], k);
        if values().all(|v| v == first) {
            return 0.0;
        }
        let count = (joint * rows.len()) as f64;
        let mean = values().sum::<f64>() / count;
        values().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count
    }

    /// The covariance of output `k` in block 0 and in `block` over the base points `rows`. `mean` is
    /// its mean there in block 0.
    fn covariance(&self, block: usize, k: usize, rows: &[i32], mean: f64) -> f64 {
        let count = rows.len() as f64;
        let own = rows.iter().map(|&i| self.value(block, i, k)).sum::<f64>() / count;
        let product = |&i: &i32| (self.value(0, i, k) - mean) * (self.value(block, i, k) - own);
        rows.iter().map(product).sum::<f64>() / count
    }
}

/// The largest square in each of the first `w` columns of `f`, or NaN for a column whose sum is not
/// finite.
fn peaks(f: &[f64], columns: usize, w: usize) -> Vec<f64> {
    let mut most = crate::alloc::filled(w, 0.0f64);
    let mut sum = crate::alloc::filled(w, 0.0f64);
    for row in f.chunks_exact(columns) {
        for ((most, sum), v) in most.iter_mut().zip(&mut sum).zip(row) {
            *most = if v * v > *most { v * v } else { *most };
            *sum += v;
        }
    }
    for (most, sum) in most.iter_mut().zip(&sum) {
        if !sum.is_finite() {
            *most = f64::NAN;
        }
    }
    most
}

/// `y`, `(blocks n, s)`, holds the blocks of the design, `n` base points each. The first `joint`
/// blocks, 1 or 2, are samples of the joint distribution. `closed` and `total` name the blocks whose
/// covariance with block 0, and whose squared change from it, to read. `rows`, `(r, n)`, holds the
/// base points of each resample.
///
/// `out`, `(closed + total + 1, s, r)`, receives the closed indices, the total indices and the
/// variance of the joint blocks. That variance is 0 exactly when a resample draws one value only.
/// An index is NaN where the variance is not above 0, and where its block has a non-finite output.
/// Returns 0, or 1 when a size does not match.
#[allow(clippy::too_many_arguments)]
pub fn kucherenko(
    y: &[f64],
    n: usize,
    s: usize,
    joint: usize,
    closed: &[i32],
    total: &[i32],
    rows: &[i32],
    out: &mut [f64],
) -> i32 {
    let Some(size) = n.checked_mul(s) else {
        return 1;
    };
    if size == 0
        || rows.is_empty()
        || !y.len().is_multiple_of(size)
        || !rows.len().is_multiple_of(n)
    {
        return 1;
    }
    let (blocks, r) = (y.len() / size, rows.len() / n);
    let outside = |&b: &i32| b < 0 || b as usize >= blocks;
    if !(1..=2).contains(&joint)
        || blocks < joint
        || closed.iter().chain(total).any(outside)
        || out.len() != (closed.len() + total.len() + 1) * s * r
    {
        return 1;
    }
    let mut mean = crate::alloc::filled(s, 0.0f64);
    for row in y[..size].chunks_exact(s) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v / n as f64;
        }
    }
    let design = Design { y, n, s, mean };
    let (closed_out, rest) = out.split_at_mut(closed.len() * s * r);
    let (total_out, variance_out) = rest.split_at_mut(total.len() * s * r);
    let wide = (TASK / n.max(r)).max(1);
    let most = (MATRIX / n).clamp(1, r);
    let mut counts = crate::alloc::filled(most * n, 0.0f64);
    for first in (0..r).step_by(most) {
        let len = most.min(r - first);
        let drawn = |at: usize| &rows[(first + at) * n..][..n];
        let counts = &mut counts[..len * n];
        par::for_each_chunk(counts, n, |at, row| {
            row.fill(0.0);
            for &i in drawn(at) {
                row[i as usize] += 1.0;
            }
        });
        // The mean over each resample of each column of `f`, `(n, columns)`.
        let means = |f: &[f64], columns: usize| {
            let mut out = crate::alloc::filled(len * columns, 0.0f64);
            let share = 1.0 / n as f64;
            multiply(
                NO_TRANS, NO_TRANS, len, columns, n, share, counts, n, f, columns, 0.0, &mut out,
                columns,
            );
            out
        };

        // Per output and resample: the mean in block 0, the variance, and the largest square that
        // the one-pass covariance takes.
        let mut state = crate::alloc::filled(s * len, [f64::NAN; 3]);
        par::for_each_chunk(&mut state, wide * len, |task, part| {
            let (start, w) = (task * wide, part.len() / len);
            // The outputs in each joint block, and the sum of their squares.
            let columns = (joint + 1) * w;
            let mut f = crate::alloc::filled(n * columns, 0.0f64);
            for (i, row) in f.chunks_exact_mut(columns).enumerate() {
                let (values, squares) = row.split_at_mut(joint * w);
                let mean = &design.mean[start..start + w];
                for (b, values) in values.chunks_exact_mut(w).enumerate() {
                    let x = design.row(b, i, start, w);
                    for c in 0..w {
                        values[c] = x[c] - mean[c];
                        squares[c] += values[c] * values[c];
                    }
                }
            }
            let highest = peaks(&f, columns, joint * w);
            let sums = means(&f, columns);
            for (c, part) in part.chunks_exact_mut(len).enumerate() {
                let peaks = [highest[c], highest[(joint - 1) * w + c]];
                if peaks[0].is_nan() || peaks[1].is_nan() {
                    continue;
                }
                let highest = peaks[0].max(peaks[1]);
                for (at, part) in part.iter_mut().enumerate() {
                    let sum = |b: usize| sums[at * columns + b * w + c];
                    let centre = (0..joint).map(sum).sum::<f64>() / joint as f64;
                    let mut variance = sum(joint) / joint as f64 - centre * centre;
                    let limit = ONE_PASS * variance;
                    let one_pass = highest <= limit;
                    if !one_pass {
                        variance = design.variance(joint, start + c, drawn(at));
                    }
                    *part = [sum(0), variance, if one_pass { limit } else { -1.0 }];
                }
            }
        });
        par::for_each_chunk(variance_out, r, |k, part| {
            for (v, own) in part[first..].iter_mut().zip(&state[k * len..][..len]) {
                *v = own[1];
            }
        });

        // Column `c` of the results is output `c % s` with block `c / s` of a list. A run is a part
        // of the columns of a task with the same block: that block, the first output and the count.
        let runs = |blocks: &[i32], start: usize, w: usize| {
            let mut runs = crate::alloc::with_capacity(w);
            let mut c = start;
            while c < start + w {
                let end = (start + w).min((c / s + 1) * s);
                runs.push((blocks[c / s] as usize, c % s, end - c));
                c = end;
            }
            runs
        };
        // Per column: its block, its output and its place in the state.
        let source = |blocks: &[i32], c: usize| (blocks[c / s] as usize, c % s, c % s * len);
        // The index, where there is a variance to divide by.
        let index = |value: f64, variance: f64| {
            if variance > 0.0 {
                value / variance
            } else {
                f64::NAN
            }
        };
        par::for_each_chunk(closed_out, wide * r, |task, part| {
            let (start, w) = (task * wide, part.len() / r);
            let runs = runs(closed, start, w);
            // The outputs, and their products with those in block 0.
            let mut f = crate::alloc::filled(n * 2 * w, 0.0f64);
            for (i, row) in f.chunks_exact_mut(2 * w).enumerate() {
                let (values, products) = row.split_at_mut(w);
                let mut at = 0;
                for &(block, k, w) in &runs {
                    let (a, b) = (design.row(0, i, k, w), design.row(block, i, k, w));
                    let mean = &design.mean[k..k + w];
                    let (values, products) = (&mut values[at..at + w], &mut products[at..at + w]);
                    for c in 0..w {
                        values[c] = b[c] - mean[c];
                        products[c] = (a[c] - mean[c]) * values[c];
                    }
                    at += w;
                }
            }
            let highest = peaks(&f, 2 * w, w);
            let sums = means(&f, 2 * w);
            for (c, part) in part.chunks_exact_mut(r).enumerate() {
                let (block, k, own) = source(closed, start + c);
                for at in 0..len {
                    let [mean, variance, limit] = state[own + at];
                    let sums = &sums[at * 2 * w..][..2 * w];
                    let covariance = if highest[c].is_nan() {
                        f64::NAN
                    } else if highest[c] <= limit {
                        sums[w + c] - mean * sums[c]
                    } else {
                        design.covariance(block, k, drawn(at), mean)
                    };
                    part[first + at] = index(covariance, variance);
                }
            }
        });
        par::for_each_chunk(total_out, wide * r, |task, part| {
            let (start, w) = (task * wide, part.len() / r);
            let runs = runs(total, start, w);
            let mut f = crate::alloc::filled(n * w, 0.0f64);
            for (i, row) in f.chunks_exact_mut(w).enumerate() {
                let mut at = 0;
                for &(block, k, w) in &runs {
                    let (a, b) = (design.row(0, i, k, w), design.row(block, i, k, w));
                    for (square, (a, b)) in row[at..at + w].iter_mut().zip(a.iter().zip(b)) {
                        *square = (a - b) * (a - b);
                    }
                    at += w;
                }
            }
            let highest = peaks(&f, w, w);
            let sums = means(&f, w);
            for (c, part) in part.chunks_exact_mut(r).enumerate() {
                let (_, _, own) = source(total, start + c);
                for at in 0..len {
                    let change = if highest[c].is_nan() {
                        f64::NAN
                    } else {
                        0.5 * sums[at * w + c]
                    };
                    part[first + at] = index(change, state[own + at][1]);
                }
            }
        });
    }
    0
}
