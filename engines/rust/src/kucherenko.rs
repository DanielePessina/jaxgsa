//! The Kucherenko kernel: the closed and the total indices from the blocks of a conditional design,
//! on the sample and on resamples of its base points.
//!
//! A block that keeps some inputs of the joint sample gives the closed index of these inputs, by the
//! covariance with the joint sample, and the total index of the others, by the squared change.

use crate::draws::{cancels, variance_of, Draws};
use crate::par;

/// The blocks of a design, and the mean of each output over the first block.
struct Design<'a> {
    y: &'a [f64],
    n: usize,
    s: usize,
    mean: Vec<f64>,
}

impl Design<'_> {
    /// Output `k` at base point `i` of a block, less the mean.
    fn value(&self, block: usize, i: i32, k: usize) -> f64 {
        self.y[(block * self.n + i as usize) * self.s + k] - self.mean[k]
    }

    /// The outputs `k..k + w` of a block, with their means still in them, at the base points from
    /// `i` on.
    fn rows(&self, block: usize, i: usize, k: usize, w: usize) -> impl Iterator<Item = &[f64]> {
        let from = &self.y[(block * self.n + i) * self.s..];
        from.chunks_exact(self.s).map(move |row| &row[k..k + w])
    }

    /// The covariance of output `k` in block 0 and in `block` over the base points `rows`. `mean` is
    /// its mean there in block 0.
    fn covariance(&self, block: usize, k: usize, rows: &[i32], mean: f64) -> f64 {
        let count = rows.len() as f64;
        let own = rows.iter().map(|&i| self.value(block, i, k)).sum::<f64>() / count;
        let product = |&i: &i32| (self.value(0, i, k) - mean) * (self.value(block, i, k) - own);
        rows.iter().map(product).sum::<f64>() / count
    }

    /// The columns `start..start + w`, where column `c` is output `c % s` in block `blocks[c / s]`.
    /// Each part is a block, its first output, its place in the columns and the number of outputs.
    fn columns(&self, blocks: &[i32], start: usize, w: usize) -> Vec<(usize, usize, usize, usize)> {
        let mut parts = crate::alloc::with_capacity(w);
        let mut c = start;
        while c < start + w {
            let end = (start + w).min((c / self.s + 1) * self.s);
            parts.push((blocks[c / self.s] as usize, c % self.s, c - start, end - c));
            c = end;
        }
        parts
    }
}

/// An index, or NaN where there is no variance to divide by or the block has a non-finite output.
fn index(value: f64, variance: f64) -> f64 {
    if variance > 0.0 && value.is_finite() {
        value / variance
    } else {
        f64::NAN
    }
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
    for (first, draws) in Draws::blocks(rows, n) {
        let len = draws.len();
        // Per output and resample: the mean in block 0 and the variance.
        let mut state = crate::alloc::filled(s * len, [f64::NAN; 2]);
        let wide = draws.per_task(s);
        par::for_each_chunk(&mut state, wide * len, |task, part| {
            let (start, w) = (task * wide, part.len() / len);
            // The outputs in each joint block, and the sum of their squares.
            let columns = (joint + 1) * w;
            let found = draws.means(columns, |i, f| {
                f.fill(0.0);
                let mean = &design.mean[start..start + w];
                for b in 0..joint {
                    let rows = f.chunks_exact_mut(columns);
                    for (row, x) in rows.zip(design.rows(b, i, start, w)) {
                        let (values, squares) = row.split_at_mut(joint * w);
                        let values = &mut values[b * w..][..w];
                        for c in 0..w {
                            values[c] = x[c] - mean[c];
                            squares[c] += values[c] * values[c];
                        }
                    }
                }
            });
            for (at, found) in found.chunks_exact(columns).enumerate() {
                for c in 0..w {
                    let mean = (0..joint).map(|b| found[b * w + c]).sum::<f64>() / joint as f64;
                    let mut variance = found[joint * w + c] / joint as f64 - mean * mean;
                    if cancels(mean, variance) {
                        let rows = draws.rows_of(at).iter();
                        variance = variance_of((0..joint).flat_map(|b| {
                            let design = &design;
                            rows.clone().map(move |&i| design.value(b, i, start + c))
                        }));
                    }
                    part[c * len + at] = [found[c], variance];
                }
            }
        });
        par::for_each_chunk(variance_out, r, |k, part| {
            for (v, own) in part[first..].iter_mut().zip(&state[k * len..][..len]) {
                *v = own[1];
            }
        });

        let wide = draws.per_task(closed.len() * s);
        par::for_each_chunk(closed_out, wide * r, |task, part| {
            let (start, w) = (task * wide, part.len() / r);
            let parts = design.columns(closed, start, w);
            // The outputs, and their products with those in block 0.
            let found = draws.means(2 * w, |i, f| {
                for &(block, k, at, wide) in &parts {
                    let mean = &design.mean[k..k + wide];
                    let pairs = design
                        .rows(0, i, k, wide)
                        .zip(design.rows(block, i, k, wide));
                    for (row, (a, b)) in f.chunks_exact_mut(2 * w).zip(pairs) {
                        let (values, products) = row.split_at_mut(w);
                        let values = &mut values[at..at + wide];
                        let products = &mut products[at..at + wide];
                        for c in 0..wide {
                            values[c] = b[c] - mean[c];
                            products[c] = (a[c] - mean[c]) * values[c];
                        }
                    }
                }
            });
            for (c, part) in part.chunks_exact_mut(r).enumerate() {
                let (block, k) = (closed[(start + c) / s] as usize, (start + c) % s);
                for (at, out) in part[first..first + len].iter_mut().enumerate() {
                    let [mean, variance] = state[k * len + at];
                    let (own, product) = (found[2 * at * w + c], found[(2 * at + 1) * w + c]);
                    let mut covariance = product - mean * own;
                    if variance > 0.0 && (cancels(mean, variance) || cancels(own, variance)) {
                        covariance = design.covariance(block, k, draws.rows_of(at), mean);
                    }
                    *out = index(covariance, variance);
                }
            }
        });

        let wide = draws.per_task(total.len() * s);
        par::for_each_chunk(total_out, wide * r, |task, part| {
            let (start, w) = (task * wide, part.len() / r);
            let parts = design.columns(total, start, w);
            let found = draws.means(w, |i, f| {
                for &(block, k, at, wide) in &parts {
                    let pairs = design
                        .rows(0, i, k, wide)
                        .zip(design.rows(block, i, k, wide));
                    for (row, (a, b)) in f.chunks_exact_mut(w).zip(pairs) {
                        let squares = &mut row[at..at + wide];
                        for c in 0..wide {
                            squares[c] = (a[c] - b[c]) * (a[c] - b[c]);
                        }
                    }
                }
            });
            for (c, part) in part.chunks_exact_mut(r).enumerate() {
                let own = (start + c) % s * len;
                for (at, out) in part[first..first + len].iter_mut().enumerate() {
                    *out = index(0.5 * found[at * w + c], state[own + at][1]);
                }
            }
        });
    }
    0
}
