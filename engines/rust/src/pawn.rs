//! The PAWN kernel: the largest gap between the distribution of the output and its distribution in
//! each class of each input, on the sample and on resamples of its rows.
//!
//! The rows are sorted by output once, and then listed class by class. One pass over the rows of a
//! class gives its largest gap, each row counted as often as it was drawn. Between two points of a
//! class the overall distribution only rises, so the largest gap is next to one of its own points,
//! and no other place needs a look. The pass takes the same steps for every resample, so it takes a
//! few of them together, as one short vector.

use crate::order::sorted_places;
use crate::par;
use crate::rows::sum_of;
use crate::vector::Vector;

/// Statistics over the classes, as the Python side passes them. Any other number is the mean.
const MEDIAN: u64 = 0;
const LARGEST: u64 = 1;
/// Most output slices whose sorted rows are in memory at a time, and most places in classes they may
/// hold together: 2^27, or 512 MiB.
const SLICES: usize = 32;
const HELD: usize = 1 << 27;
/// Resamples that one pass over the rows takes together.
const LANES: usize = 8;

/// The classes of the rows, the same for every output.
struct Classes<'a> {
    /// The class of each row for each input, `(d, n)`. The last class holds the rows of none.
    of: &'a [i32],
    /// The rows of the sample in each class and the classes before it, `(d, wide)`.
    ends: Vec<usize>,
    n: usize,
    wide: usize,
}

fn classes_of(class: &[i32], n: usize, wide: usize) -> Classes<'_> {
    let mut ends = crate::alloc::filled(class.len() / n * wide, 0);
    for (own, by_input) in ends.chunks_exact_mut(wide).zip(class.chunks_exact(n)) {
        for &c in by_input {
            own[c as usize] += 1;
        }
        let mut sum = 0;
        for end in own {
            sum += *end;
            *end = sum;
        }
    }
    Classes {
        of: class,
        ends,
        n,
        wide,
    }
}

/// The rows in ascending order of one output, NaN last. A place is a position in this order.
struct Ladder {
    rows: Vec<u32>,
    /// Where the group of equal outputs of each place starts, and where it ends.
    group: Vec<(u32, u32)>,
    /// The places of each class of each input, `(d, n)`: class after class, each in order.
    places: Vec<u32>,
}

fn ladder_of(y: &[f64], classes: &Classes) -> Ladder {
    let Classes { of, n, wide, .. } = *classes;
    let sorted = sorted_places(y.iter().copied());
    let mut group = crate::alloc::with_capacity(n);
    // NaN differs from itself, so each NaN is a group of its own.
    for equal in sorted.chunk_by(|a, b| a.0 == b.0) {
        let start = group.len();
        let ends = (start as u32, (start + equal.len()) as u32);
        group.resize(start + equal.len(), ends);
    }
    let rows = crate::alloc::collected(sorted.iter().map(|&(_, i)| i as u32));
    // Its memory then serves the next buffer.
    drop(sorted);
    let mut places = crate::alloc::filled(of.len(), 0);
    let mut next = Vec::with_capacity(wide);
    let inputs = of.chunks_exact(n).zip(classes.ends.chunks_exact(wide));
    for (own, (by_input, ends)) in places.chunks_exact_mut(n).zip(inputs) {
        next.clear();
        next.push(0);
        next.extend_from_slice(&ends[..wide - 1]);
        for (place, &i) in rows.iter().enumerate() {
            let at = &mut next[by_input[i as usize] as usize];
            own[*at] = place as u32;
            *at += 1;
        }
    }
    Ladder {
        rows,
        group,
        places,
    }
}

/// `L` resamples: how often they hold each row, and the rows they hold of each class, `(d, wide)`.
struct Draws<const L: usize> {
    counts: Vec<[i32; L]>,
    sizes: Vec<[i32; L]>,
}

/// `a + b`. A sum of draws is at most `n`, so it always fits.
#[inline(always)]
fn sum<const L: usize>(a: [i32; L], b: [i32; L]) -> [i32; L] {
    std::array::from_fn(|k| a[k].wrapping_add(b[k]))
}

#[inline(always)]
fn real<const L: usize>(x: [i32; L]) -> [f64; L] {
    x.map(f64::from)
}

fn draws_of<const L: usize>(rows: &[i32], classes: &Classes) -> Draws<L> {
    let Classes { of, n, wide, .. } = *classes;
    let mut counts = crate::alloc::filled(n, [0; L]);
    for (k, own) in rows.chunks_exact(n).enumerate() {
        for &i in own {
            counts[i as usize][k] += 1;
        }
    }
    let mut sizes = crate::alloc::filled(classes.ends.len(), [0; L]);
    for (own, by_input) in sizes.chunks_exact_mut(wide).zip(of.chunks_exact(n)) {
        for (&c, &count) in by_input.iter().zip(&counts) {
            let size = &mut own[c as usize];
            *size = sum(*size, count);
        }
    }
    Draws { counts, sizes }
}

/// The largest gap of one class with `size` draws, times `n` and `size`.
///
/// `below` has the draws of all rows before each place. With `own` of them in the class, the gap is
/// `|below size - own n|`. This is a whole number, and exact below 2^53. Without
/// the bars it falls at a place of the class and rises between two of them. So its highest value is
/// just before a group of equal outputs, and its lowest just after one. Inside a group with several
/// rows of the class, `own` is too large for a value before the group and too small for one after
/// it. Such a value is less extreme than the right one, so it changes nothing.
fn gap<const L: usize>(
    below: &[[i32; L]],
    group: &[(u32, u32)],
    places: &[u32],
    size: [f64; L],
) -> [f64; L] {
    let n = [group.len() as f64; L];
    let mut own_n = [0.0; L];
    let (mut high, mut low) = ([0.0; L], [0.0; L]);
    for &place in places {
        let place = place as usize;
        let (start, end) = group[place];
        let before = real(below[start as usize]).mul(size).sub(own_n);
        let drawn = real(below[place + 1]).sub(real(below[place]));
        own_n = own_n.add(drawn.mul(n));
        let after = real(below[end as usize]).mul(size).sub(own_n);
        for k in 0..L {
            high[k] = if before[k] > high[k] {
                before[k]
            } else {
                high[k]
            };
            low[k] = if after[k] < low[k] { after[k] } else { low[k] };
        }
    }
    std::array::from_fn(|k| high[k].max(-low[k]))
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

/// The PAWN index of every input for one output and `L` resamples.
fn pawn_indices<const L: usize>(
    ladder: &Ladder,
    draws: &Draws<L>,
    classes: &Classes,
    statistic: u64,
) -> Vec<[f64; L]> {
    let Classes { n, wide, .. } = *classes;
    let mut below = crate::alloc::with_capacity(n + 1);
    let mut so_far = [0; L];
    below.push(so_far);
    for &i in &ladder.rows {
        so_far = sum(so_far, draws.counts[i as usize]);
        below.push(so_far);
    }
    let mut gaps = Vec::with_capacity(wide - 1);
    let mut valid = Vec::with_capacity(wide - 1);
    let inputs = ladder
        .places
        .chunks_exact(n)
        .zip(classes.ends.chunks_exact(wide))
        .zip(draws.sizes.chunks_exact(wide));
    inputs
        .map(|((places, ends), sizes)| {
            gaps.clear();
            let mut start = 0;
            for (&end, &size) in ends.iter().zip(sizes).take(wide - 1) {
                gaps.push(gap(&below, &ladder.group, &places[start..end], real(size)));
                start = end;
            }
            std::array::from_fn(|k| {
                valid.clear();
                for (gap, size) in gaps.iter().zip(sizes) {
                    if size[k] >= 2 {
                        valid.push(gap[k] / (n as f64 * f64::from(size[k])));
                    }
                }
                summary(&mut valid, statistic)
            })
        })
        .collect()
}

/// Fills `out`, `(r, s, d)`, for the resamples in `rows`, at most `L`, and the outputs from `first`
/// on.
fn fill<const L: usize>(
    ladders: &[Ladder],
    rows: &[i32],
    classes: &Classes,
    statistic: u64,
    first: usize,
    out: &mut [f64],
) {
    let draws = draws_of::<L>(rows, classes);
    let found = par::map(ladders, |ladder| {
        pawn_indices(ladder, &draws, classes, statistic)
    });
    let (d, r) = (classes.of.len() / classes.n, rows.len() / classes.n);
    for (k, own) in out.chunks_exact_mut(out.len() / r).enumerate() {
        for (to, from) in own[first * d..].chunks_exact_mut(d).zip(&found) {
            for (index, by_input) in to.iter_mut().zip(from) {
                *index = by_input[k];
            }
        }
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
    // The numbers of classes and rows are i32, so `classes` and `n` must fit in one.
    if n == 0
        || class.is_empty()
        || classes > i32::MAX as usize
        || n > i32::MAX as usize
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
    let classes = classes_of(class, n, wide);
    let many = (HELD / class.len()).clamp(1, SLICES);
    for first in (0..s).step_by(many) {
        let slices: Vec<usize> = (first..(first + many).min(s)).collect();
        let ladders = par::map(&slices, |&t| ladder_of(&y[t * n..(t + 1) * n], &classes));
        par::for_each_chunk(out, LANES * s * d, |at, own| {
            let rows = &rows[at * LANES * n..][..own.len() / (s * d) * n];
            if rows.len() == n {
                fill::<1>(&ladders, rows, &classes, statistic, first, own);
            } else {
                fill::<LANES>(&ladders, rows, &classes, statistic, first, own);
            }
        });
    }
    0
}
