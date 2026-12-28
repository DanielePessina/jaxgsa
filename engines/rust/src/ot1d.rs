//! Optimal transport between the distribution of each output and its distribution in each class of
//! each input, in one dimension, where the best plan joins equal quantiles.
//!
//! Each output is sorted once. A resample is then one pass over that order, each row counted as
//! often as it was drawn, and the members of a class come up in ascending order without a sort of
//! their own.
//!
//! The k-th smallest of the `c` members of a class holds the mass between the quantiles `k / c` and
//! `(k + 1) / c`. Over this slot the cost is the variance of the sample's quantiles plus the
//! squared gap between their mean and the member. Only the gap depends on the class, not only on
//! its size.

use crate::order::sorted_places;
use crate::par;
use crate::real::Real;
use crate::rows::{sum_of, sum_squares};
use crate::series::make_room;

/// Resamples that are in memory at a time.
const BATCH: usize = 32;
/// Most parts that the cells of a batch are split into.
const PARTS: usize = 64;

/// `n` rows, `d` inputs, `m` classes and `wide` places per class.
#[derive(Clone, Copy)]
struct Split {
    n: usize,
    d: usize,
    m: usize,
    wide: usize,
}

/// One output with a mean of zero: its values in ascending order, and the row of each.
struct Sorted {
    value: Vec<f64>,
    row: Vec<usize>,
    finite: bool,
}

fn sorted_output(y: &[f64]) -> Sorted {
    let mean = sum_of(y) / y.len() as f64;
    let sorted = sorted_places(y.iter().copied());
    Sorted {
        value: crate::alloc::collected(sorted.iter().map(|(v, _)| v - mean)),
        row: crate::alloc::collected(sorted.iter().map(|&(_, i)| i)),
        finite: y.iter().all(|v| v.is_finite()),
    }
}

/// A resample. The copies of row `i` have the places `start[i]..start[i + 1]`, and `class`,
/// `(n, d)`, holds the class of each place for each input.
struct Resample {
    start: Vec<usize>,
    class: Vec<i32>,
    /// The size of each class, `(d, m)`, the different sizes, and the position of each class's size
    /// among them, `(d, m)`.
    size: Vec<usize>,
    sizes: Vec<usize>,
    kind: Vec<usize>,
}

/// `members`, `(d, m, wide)`, holds the rows of each class and `counts`, `(d, m)`, how many there
/// are. None when the classes of an input do not hold each drawn row as often as it was drawn.
fn resample_of(rows: &[i32], members: &[i32], counts: &[i32], g: Split) -> Option<Resample> {
    let mut start = crate::alloc::filled(g.n + 1, 0);
    for &i in rows {
        start[i as usize + 1] += 1;
    }
    for i in 0..g.n {
        start[i + 1] += start[i];
    }
    let mut class = crate::alloc::filled(g.d * g.n, 0);
    let size: Vec<usize> = counts.iter().map(|&c| c as usize).collect();
    let mut sizes = Vec::new();
    let mut kind = crate::alloc::filled(size.len(), 0);
    let mut next = crate::alloc::filled(g.n, 0);
    for j in 0..g.d {
        next.copy_from_slice(&start[..g.n]);
        for c in 0..g.m {
            let k = j * g.m + c;
            if size[k] == 0 {
                continue;
            }
            kind[k] = sizes.iter().position(|&s| s == size[k]).unwrap_or_else(|| {
                sizes.push(size[k]);
                sizes.len() - 1
            });
            for &i in &members[k * g.wide..k * g.wide + size[k]] {
                let i = i as usize;
                if i >= g.n || next[i] == start[i + 1] {
                    return None;
                }
                class[next[i] * g.d + j] = c as i32;
                next[i] += 1;
            }
        }
        if next != start[1..] {
            return None;
        }
    }
    Some(Resample {
        start,
        class,
        size,
        sizes,
        kind,
    })
}

/// Buffers of one task.
struct Room {
    /// The resampled output in ascending order, and the place of each value.
    value: Vec<f64>,
    place: Vec<usize>,
    /// The means of the slots, one class size after the other, and per size its first slot and the
    /// cost inside its slots.
    centre: Vec<f64>,
    first: Vec<usize>,
    spread: Vec<f64>,
    /// The members of the classes, `(d, n)`, and per input and class the place of the next one.
    member: Vec<f64>,
    next: Vec<usize>,
}

impl Room {
    fn new(g: Split) -> Self {
        Self {
            value: crate::alloc::filled(g.n, 0.0),
            place: crate::alloc::filled(g.n, 0),
            centre: Vec::new(),
            first: Vec::new(),
            spread: Vec::new(),
            member: crate::alloc::filled(g.d * g.n, 0.0),
            next: crate::alloc::filled(g.d * g.m, 0),
        }
    }
}

/// Fills `centre` with the mean of the sorted sample `x` over each of its `centre.len()` equal
/// slots, and returns the cost of joining every slot to its own mean.
fn slot_means(x: &[f64], centre: &mut [f64]) -> f64 {
    // The products of `n` and `c` need 64 bits.
    let (n, c) = (x.len() as u64, centre.len() as u64);
    let mut total = 0.0;
    for (k, centre) in (0..c).zip(centre) {
        // Lengths are in units of 1 / (n c): a value of the sample has length c, and a slot has n.
        let (from, to) = (k * n, (k + 1) * n);
        let (first, stop) = (from / c, to.div_ceil(c));
        let slot = &x[first as usize..stop as usize];
        let share = |i: u64| (((i + 1) * c).min(to) - (i * c).max(from)) as f64;
        // Sums of the distance to the first value keep the digits of a narrow slot.
        let origin = slot[0];
        let mut mean = 0.0;
        for (i, v) in (first..stop).zip(slot) {
            mean += share(i) * (v - origin);
        }
        *centre = origin + mean / n as f64;
        for (i, v) in (first..stop).zip(slot) {
            let e = v - *centre;
            total += share(i) * e * e;
        }
    }
    total / (n * c) as f64
}

/// The sum of the squared differences of `x` and `y`.
fn sum_gaps(x: &[f64], y: &[f64]) -> f64 {
    let (a, a_rest) = x.as_chunks::<4>();
    let (b, b_rest) = y.as_chunks::<4>();
    let mut lane = [0.0; 4];
    for (u, v) in a.iter().zip(b) {
        for k in 0..4 {
            let e = u[k] - v[k];
            lane[k] = Real::mul_add(e, e, lane[k]);
        }
    }
    let mut total = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (u, v) in a_rest.iter().zip(b_rest) {
        total += (u - v) * (u - v);
    }
    total
}

/// Writes the total, the advective and the diffusive index of each input, each of length `d`, and
/// then 1 for a resample without variance, where they are zero. All are NaN for an output that is
/// not finite.
fn ot_indices(y: &Sorted, r: &Resample, g: Split, w: &mut Room, out: &mut [f64]) {
    let (indices, flat) = out.split_at_mut(3 * g.d);
    flat[0] = 1.0;
    if !y.finite {
        indices.fill(f64::NAN);
        return;
    }
    let mut at = 0;
    for (&v, &i) in y.value.iter().zip(&y.row) {
        for place in r.start[i]..r.start[i + 1] {
            w.value[at] = v;
            w.place[at] = place;
            at += 1;
        }
    }
    if w.value[0] == w.value[g.n - 1] {
        indices.fill(0.0);
        return;
    }
    flat[0] = 0.0;
    let n = g.n as f64;
    let mean = sum_of(&w.value) / n;
    // Twice the sample variance.
    let scale = 2.0 * sum_squares(&w.value, mean) / (n - 1.0);

    // The slots of all class sizes, one size after the other.
    make_room(&mut w.centre, r.sizes.iter().sum());
    w.spread.clear();
    w.first.clear();
    let mut from = 0;
    for &c in &r.sizes {
        w.first.push(from);
        w.spread
            .push(slot_means(&w.value, &mut w.centre[from..from + c]));
        from += c;
    }

    // The members of every class in ascending order. The classes of one input lie one after the
    // other, and those of all inputs fill `member`.
    let mut at = 0;
    for (next, &size) in w.next.iter_mut().zip(&r.size) {
        *next = at;
        at += size;
    }
    for (&v, &place) in w.value.iter().zip(&w.place) {
        let class = &r.class[place * g.d..(place + 1) * g.d];
        for (&c, next) in class.iter().zip(w.next.chunks_exact_mut(g.m)) {
            let next = &mut next[c as usize];
            w.member[*next] = v;
            *next += 1;
        }
    }
    let (totals, parts) = indices.split_at_mut(g.d);
    let (advectives, diffusives) = parts.split_at_mut(g.d);
    for j in 0..g.d {
        let (mut total, mut advective, mut diffusive) = (0.0, 0.0, 0.0);
        for c in j * g.m..(j + 1) * g.m {
            let size = r.size[c];
            if size == 0 {
                continue;
            }
            let own = &w.member[w.next[c] - size..w.next[c]];
            let kind = r.kind[c];
            let centre = &w.centre[w.first[kind]..w.first[kind] + size];
            let cost = w.spread[kind] + sum_gaps(own, centre) / size as f64;
            let shift = sum_of(own) / size as f64 - mean;
            let share = size as f64 / n;
            total += share * cost;
            advective += share * shift * shift;
            // Rounding can take the difference below zero.
            diffusive += share * (cost - shift * shift).max(0.0);
        }
        totals[j] = total / scale;
        advectives[j] = advective / scale;
        diffusives[j] = diffusive / scale;
    }
}

/// `y` is `(s, n)`, with squares that neither overflow nor vanish. `rows`, `(r, n)`, holds the rows
/// of each resample. `members`, `(r, d, m, wide)`, holds the rows of each class of each input and
/// `counts`, `(r, d, m)`, how many there are; the classes of an input split the resample. `out`,
/// `(r, s, 3 d + 1)`, receives what `ot_indices` writes. Returns 0, or 1 when a size does not match
/// or the classes do not split a resample.
#[allow(clippy::too_many_arguments)]
pub fn ot1d(
    y: &[f64],
    rows: &[i32],
    members: &[i32],
    counts: &[i32],
    n: usize,
    d: usize,
    m: usize,
    out: &mut [f64],
) -> i32 {
    // A class number is an i32, so `m` must fit in one.
    if n < 2
        || d == 0
        || m == 0
        || m > i32::MAX as usize
        || y.is_empty()
        || !y.len().is_multiple_of(n)
        || rows.is_empty()
        || !rows.len().is_multiple_of(n)
    {
        return 1;
    }
    let (s, r) = (y.len() / n, rows.len() / n);
    let split = d.checked_mul(m);
    if split.and_then(|v| v.checked_mul(r)) != Some(counts.len())
        || !members.len().is_multiple_of(counts.len())
        || d.checked_mul(n).is_none()
    {
        return 1;
    }
    let cell = d.checked_mul(3).and_then(|v| v.checked_add(1));
    let block = cell.and_then(|v| v.checked_mul(s));
    if block.and_then(|v| v.checked_mul(r)) != Some(out.len()) {
        return 1;
    }
    let wide = members.len() / counts.len();
    let g = Split { n, d, m, wide };
    if rows.iter().any(|&i| i < 0 || i as usize >= n)
        || members.iter().any(|&i| i < 0)
        || counts.iter().any(|&c| c < 0 || c as usize > wide)
    {
        return 1;
    }
    let (cell, split) = (3 * d + 1, d * m);
    let held = split * wide;
    let outputs: Vec<&[f64]> = y.chunks_exact(n).collect();
    let sorted = par::map(&outputs, |y| sorted_output(y));
    let resamples: Vec<usize> = (0..r).collect();
    for (batch, out) in resamples
        .chunks(BATCH)
        .zip(out.chunks_mut(BATCH * s * cell))
    {
        let draws = par::map(batch, |&at| {
            resample_of(
                &rows[at * n..(at + 1) * n],
                &members[at * held..(at + 1) * held],
                &counts[at * split..(at + 1) * split],
                g,
            )
        });
        let Some(draws) = draws.into_iter().collect::<Option<Vec<_>>>() else {
            return 1;
        };
        let block = (batch.len() * s).div_ceil(PARTS);
        par::for_each_chunk(out, block * cell, |b, part| {
            let mut w = Room::new(g);
            for (k, out) in part.chunks_exact_mut(cell).enumerate() {
                let at = b * block + k;
                ot_indices(&sorted[at % s], &draws[at / s], g, &mut w, out);
            }
        });
    }
    0
}
