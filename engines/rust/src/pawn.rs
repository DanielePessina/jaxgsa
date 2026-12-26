//! The PAWN kernel: the largest gap between the distribution of the output and its distribution in
//! each class of each input, on the sample and on resamples of its rows.
//!
//! The rows are sorted by output once. A resample is then one pass over that order, each row
//! counted as often as it was drawn. Between two points of a class the overall distribution only
//! rises, so the largest gap of a class is next to one of its own points, and no other place needs
//! a look.

use crate::order::sorted_places;
use crate::par;
use crate::rows::sum_of;

/// Statistics over the classes, as the Python side passes them. Any other number is the mean.
const MEDIAN: u64 = 0;
const LARGEST: u64 = 1;
/// Most output slices whose sorted rows are in memory at a time, and most class numbers they may
/// hold together: 2^27, or 512 MiB.
const SLICES: usize = 32;
const HELD: usize = 1 << 27;
/// From this many resamples on, each core takes whole resamples; below it, output slices.
const RESAMPLES: usize = 4;

/// The rows in ascending order of one output, NaN last.
struct Ladder {
    rows: Vec<usize>,
    /// The class of each of these rows for each input, `(d, n)`.
    class: Vec<i32>,
    /// Where each group of equal outputs ends; empty when no two outputs are equal.
    ends: Vec<usize>,
}

fn ladder_of(y: &[f64], class: &[i32]) -> Ladder {
    let n = y.len();
    let sorted = sorted_places(y.iter().copied());
    // NaN differs from itself, so each NaN is a group of its own.
    let mut ends: Vec<usize> = (1..n).filter(|&j| sorted[j].0 != sorted[j - 1].0).collect();
    ends.push(n);
    if ends.len() == n {
        ends.clear();
    }
    let rows: Vec<usize> = sorted.into_iter().map(|(_, i)| i).collect();
    let mut own = Vec::with_capacity(class.len());
    for by_input in class.chunks_exact(n) {
        own.extend(rows.iter().map(|&i| by_input[i]));
    }
    Ladder {
        rows,
        class: own,
        ends,
    }
}

/// A resample: how often it holds each row, and the rows it holds of each class, `(d, wide)`.
struct Draw {
    counts: Vec<i64>,
    sizes: Vec<i64>,
}

fn draw_of(rows: &[i32], class: &[i32], d: usize, wide: usize) -> Draw {
    let n = rows.len();
    let mut counts = crate::alloc::filled(n, 0);
    for &i in rows {
        counts[i as usize] += 1;
    }
    let mut sizes = crate::alloc::filled(d * wide, 0);
    for (own, by_input) in sizes.chunks_exact_mut(wide).zip(class.chunks_exact(n)) {
        for (&c, &count) in by_input.iter().zip(&counts) {
            own[c as usize] += count;
        }
    }
    Draw { counts, sizes }
}

/// The largest gap of every class of one input, times `n` and the size of the class.
///
/// `counts` and `class` are in the order of the output. With `at` rows so far, `below` of them in
/// the class, the gap is `|at size - below n|`, an exact integer.
fn gaps(
    counts: &[i64],
    class: &[i32],
    ends: &[usize],
    sizes: &[i64],
    below: &mut [i64],
    out: &mut [i64],
) {
    let n = counts.len() as i64;
    below.fill(0);
    out.fill(0);
    let mut at = 0;
    if ends.is_empty() {
        // A row that was not drawn changes nothing, and a look at it does no harm.
        for (&c, &count) in class.iter().zip(counts) {
            let c = c as usize;
            let size = sizes[c];
            let gap = at * size - below[c] * n;
            let after = gap + count * (size - n);
            out[c] = out[c].max(gap.abs()).max(after.abs());
            below[c] += count;
            at += count;
        }
        return;
    }
    let mut start = 0;
    for &stop in ends {
        let group = &class[start..stop];
        for &c in group {
            let c = c as usize;
            out[c] = out[c].max((at * sizes[c] - below[c] * n).abs());
        }
        for (&c, &count) in group.iter().zip(&counts[start..stop]) {
            below[c as usize] += count;
            at += count;
        }
        for &c in group {
            let c = c as usize;
            out[c] = out[c].max((at * sizes[c] - below[c] * n).abs());
        }
        start = stop;
    }
}

/// The statistic of the values in `x`, which it may reorder. NaN when there are none.
fn summary(x: &mut [f64], statistic: u64) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    match statistic {
        MEDIAN => {
            x.sort_unstable_by(f64::total_cmp);
            let half = x.len() / 2;
            if x.len() % 2 == 1 {
                x[half]
            } else {
                0.5 * (x[half - 1] + x[half])
            }
        }
        LARGEST => x.iter().copied().fold(0.0, f64::max),
        _ => sum_of(x) / x.len() as f64,
    }
}

/// The PAWN index of every input for one output and one resample.
fn pawn_indices(ladder: &Ladder, draw: &Draw, wide: usize, statistic: u64, out: &mut [f64]) {
    let n = ladder.rows.len();
    let counts: Vec<i64> = ladder.rows.iter().map(|&i| draw.counts[i]).collect();
    let mut below = crate::alloc::filled(wide, 0);
    let mut most = crate::alloc::filled(wide, 0);
    let mut valid = Vec::new();
    let inputs = ladder
        .class
        .chunks_exact(n)
        .zip(draw.sizes.chunks_exact(wide));
    for (index, (class, sizes)) in out.iter_mut().zip(inputs) {
        gaps(&counts, class, &ladder.ends, sizes, &mut below, &mut most);
        valid.clear();
        // The last class holds the rows that belong to none.
        for (&gap, &size) in most.iter().zip(sizes).take(wide - 1) {
            if size >= 2 {
                valid.push(gap as f64 / (n as i64 * size) as f64);
            }
        }
        *index = summary(&mut valid, statistic);
    }
}

/// `y` is `(s, n)`. `class`, `(d, n)`, holds the class of each row for each input, from 0 to
/// `classes`, where `classes` stands for none. `rows`, `(r, n)`, holds the rows of each resample.
/// `out`, `(r, s, d)`, receives the statistic over the classes with two rows or more, NaN when
/// there are none. Returns 0, or 1 when a size does not match.
pub fn pawn(
    y: &[f64],
    class: &[i32],
    rows: &[i32],
    n: usize,
    classes: usize,
    statistic: u64,
    out: &mut [f64],
) -> i32 {
    // A class number is an i32, so `classes` must fit in one.
    if n == 0
        || class.is_empty()
        || classes > i32::MAX as usize
        || !y.len().is_multiple_of(n)
        || !class.len().is_multiple_of(n)
        || !rows.len().is_multiple_of(n)
    {
        return 1;
    }
    let (s, d, r) = (y.len() / n, class.len() / n, rows.len() / n);
    let wide = classes + 1;
    if d.checked_mul(wide).is_none() {
        return 1;
    }
    let Some(total) = r.checked_mul(s).and_then(|v| v.checked_mul(d)) else {
        return 1;
    };
    if out.len() != total {
        return 1;
    }
    if total == 0 {
        return 0;
    }
    let many = (HELD / class.len()).clamp(1, SLICES);
    for first in (0..s).step_by(many) {
        let slices: Vec<usize> = (first..(first + many).min(s)).collect();
        let ladders = par::map(&slices, |&t| ladder_of(&y[t * n..(t + 1) * n], class));
        let block = first * d..(first + slices.len()) * d;
        if r >= RESAMPLES {
            par::for_each_chunk(out, s * d, |at, own| {
                let draw = draw_of(&rows[at * n..(at + 1) * n], class, d, wide);
                for (ladder, part) in ladders.iter().zip(own[block.clone()].chunks_exact_mut(d)) {
                    pawn_indices(ladder, &draw, wide, statistic, part);
                }
            });
        } else {
            for (own, rows) in out.chunks_exact_mut(s * d).zip(rows.chunks_exact(n)) {
                let draw = draw_of(rows, class, d, wide);
                par::for_each_chunk(&mut own[block.clone()], d, |t, part| {
                    pawn_indices(&ladders[t], &draw, wide, statistic, part);
                });
            }
        }
    }
    0
}
