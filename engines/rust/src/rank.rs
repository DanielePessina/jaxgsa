//! The rank kernel: the lag-one autocovariance of each output slice along the order of each input,
//! on the whole sample and on subsamples of its rows.

use crate::order::sorted_places;
use crate::par;
use crate::rows::{sum_of, sum_squares};

/// From this many estimates on, each core takes whole estimates; below it, output slices.
const SHARED: usize = 4;
/// Most parts that the output slices of one estimate are split into.
const PARTS: usize = 32;

/// The rows of the sample in the order of one input, equal inputs in row order.
struct Order {
    rows: Vec<usize>,
    /// Dense rank of each row; empty when no two inputs are equal.
    group: Vec<usize>,
    groups: usize,
}

/// Sorts the sample by the input `x`. All NaN are ties, as in JAX.
fn order_of(x: &[f64]) -> Order {
    let sorted = sorted_places(x.iter().copied());
    let mut rows = crate::alloc::with_capacity(x.len());
    let mut group = crate::alloc::filled(x.len(), 0);
    let mut last = 0;
    let mut before = sorted[0].0;
    for (v, i) in sorted {
        if v != before && !(v.is_nan() && before.is_nan()) {
            last += 1;
        }
        before = v;
        rows.push(i);
        group[i] = last;
    }
    let groups = last + 1;
    if groups == x.len() {
        group.clear();
    }
    Order {
        rows,
        group,
        groups,
    }
}

/// Orders the different rows `drawn` by the input of `order`, ties as drawn. The order of the
/// sample is known, so this needs no sort. `kept[i]` is 1 for a drawn row and 0 otherwise. `out`
/// has one place more than `drawn`, whose value means nothing.
fn suborder(
    order: &Order,
    drawn: &[i32],
    kept: &[usize],
    next: &mut Vec<usize>,
    out: &mut [usize],
) {
    if order.group.is_empty() {
        let mut at = 0;
        for &i in &order.rows {
            out[at] = i;
            at += kept[i];
        }
        return;
    }
    next.clear();
    next.resize(order.groups, 0);
    for &i in drawn {
        next[order.group[i as usize]] += 1;
    }
    let mut start = 0;
    for place in next.iter_mut() {
        let count = *place;
        *place = start;
        start += count;
    }
    for &i in drawn {
        let at = &mut next[order.group[i as usize]];
        out[*at] = i as usize;
        *at += 1;
    }
}

/// The orders of all inputs in the rows `drawn`, `(d, m + 1)`; the last column means nothing.
fn suborders(orders: &[Order], drawn: &[i32], n: usize) -> Vec<usize> {
    let wide = drawn.len() + 1;
    let mut kept = crate::alloc::filled(n, 0);
    for &i in drawn {
        kept[i as usize] = 1;
    }
    let mut next = crate::alloc::with_capacity(n);
    let mut all = crate::alloc::filled(orders.len() * wide, 0);
    for (order, out) in orders.iter().zip(all.chunks_exact_mut(wide)) {
        suborder(order, drawn, &kept, &mut next, out);
    }
    all
}

/// The sum of `x[j] x[j + 1]`, where the last value pairs with the first.
fn lag_sum(x: &[f64]) -> f64 {
    let last = x.len() - 1;
    let (a, a_rest) = x[..last].as_chunks::<4>();
    let (b, b_rest) = x[1..].as_chunks::<4>();
    let mut lane = [0.0; 4];
    for (u, v) in a.iter().zip(b) {
        for k in 0..4 {
            lane[k] = u[k].mul_add(v[k], lane[k]);
        }
    }
    let mut total = (lane[0] + lane[1]) + (lane[2] + lane[3]) + x[last] * x[0];
    for (u, v) in a_rest.iter().zip(b_rest) {
        total += u * v;
    }
    total
}

/// Buffers for one slice: the centred output by row of the sample, and in some order.
struct Room {
    centred: Vec<f64>,
    row: Vec<f64>,
}

impl Room {
    fn new(n: usize, m: usize) -> Self {
        Self {
            centred: crate::alloc::filled(n, 0.0),
            row: crate::alloc::filled(m, 0.0),
        }
    }
}

/// The index of the output `y` for each input, over the rows `drawn` with their `orders`. NaN for
/// a variance below `least`.
fn slice_indices(
    y: &[f64],
    least: f64,
    drawn: &[i32],
    orders: &[usize],
    w: &mut Room,
    out: &mut [f64],
) {
    let m = drawn.len();
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for (place, &i) in w.row.iter_mut().zip(drawn) {
        let v = y[i as usize];
        *place = v;
        low = low.min(v);
        high = high.max(v);
    }
    // The second pass removes the rounding error of the first mean.
    for _ in 0..2 {
        let mean = sum_of(&w.row) / m as f64;
        for v in &mut w.row {
            *v -= mean;
        }
    }
    let total = sum_squares(&w.row, 0.0);
    if low == high || total / (m as f64) < least {
        out.fill(f64::NAN);
        return;
    }
    for (&v, &i) in w.row.iter().zip(drawn) {
        w.centred[i as usize] = v;
    }
    for (index, order) in out.iter_mut().zip(orders.chunks_exact(m + 1)) {
        // The row has `m` places, so the spare one of the order is left out.
        for (place, &i) in w.row.iter_mut().zip(order) {
            *place = w.centred[i];
        }
        *index = lag_sum(&w.row) / total;
    }
}

/// `x` is `(d, n)`, `y` is `(s, n)`, and `rows`, `(r, m)`, holds different rows for each estimate.
/// `out`, `(r, s, d)`, receives the rank estimate of the first-order indices, NaN for an output
/// with a variance below `least`. Returns 0, or 1 when a size does not match.
pub fn rank(
    y: &[f64],
    x: &[f64],
    rows: &[i32],
    n: usize,
    m: usize,
    least: f64,
    out: &mut [f64],
) -> i32 {
    if n < 2
        || m < 2
        || m > n
        || x.is_empty()
        || !x.len().is_multiple_of(n)
        || !y.len().is_multiple_of(n)
        || !rows.len().is_multiple_of(m)
    {
        return 1;
    }
    let (d, s, r) = (x.len() / n, y.len() / n, rows.len() / m);
    let Some(total) = r.checked_mul(s).and_then(|v| v.checked_mul(d)) else {
        return 1;
    };
    if out.len() != total {
        return 1;
    }
    if total == 0 {
        return 0;
    }
    let inputs: Vec<&[f64]> = x.chunks_exact(n).collect();
    let orders = par::map(&inputs, |x| order_of(x));
    if r >= SHARED {
        par::for_each_chunk(out, s * d, |at, own| {
            let drawn = &rows[at * m..(at + 1) * m];
            let orders = suborders(&orders, drawn, n);
            let mut w = Room::new(n, m);
            for (y, part) in y.chunks_exact(n).zip(own.chunks_exact_mut(d)) {
                slice_indices(y, least, drawn, &orders, &mut w, part);
            }
        });
    } else {
        let block = s.div_ceil(PARTS);
        for (own, drawn) in out.chunks_exact_mut(s * d).zip(rows.chunks_exact(m)) {
            let orders = suborders(&orders, drawn, n);
            par::for_each_chunk(own, block * d, |b, parts| {
                let mut w = Room::new(n, m);
                let slices = y[b * block * n..].chunks_exact(n);
                for (y, part) in slices.zip(parts.chunks_exact_mut(d)) {
                    slice_indices(y, least, drawn, &orders, &mut w, part);
                }
            });
        }
    }
    0
}
