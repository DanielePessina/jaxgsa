//! The classes of the input values that Borgonovo's delta, PAWN and optimal transport condition on.

use crate::order::sorted_places;
use crate::par;

/// The place of each value of column `k` among its different values. NaN is the last.
fn dense_ranks(x: &[f64], n: usize, d: usize, k: usize) -> Vec<u32> {
    let sorted = sorted_places((0..n).map(|i| x[i * d + k]));
    let mut ranks = crate::alloc::filled(n, 0);
    let mut rank = 0u32;
    let mut before = sorted[0].0;
    for (v, i) in sorted {
        if v != before && !(v.is_nan() && before.is_nan()) {
            rank += 1;
        }
        before = v;
        ranks[i] = rank;
    }
    ranks
}

/// Fills `out` with the rows of a resample by ascending rank. Equal ranks keep the order of the draw.
fn order_rows(rows: &[i32], ranks: &[u32], start: &mut [usize], out: &mut [i32]) {
    start.fill(0);
    for &r in rows {
        start[ranks[r as usize] as usize + 1] += 1;
    }
    for i in 0..start.len() - 1 {
        start[i + 1] += start[i];
    }
    for &r in rows {
        let at = &mut start[ranks[r as usize] as usize];
        out[*at] = r;
        *at += 1;
    }
}

/// Splits each resample into `m` classes of equal size by each input. `x` is `(n, d)`, and `rows`,
/// `(r, n)`, holds the rows of each resample. `out`, `(r, d, m, width)`, receives the rows of each
/// class, where `width` is the size of the largest. A smaller class has the row after it in the
/// spare place. Returns 0, or 1 when a size does not match.
pub fn classes(x: &[f64], n: usize, rows: &[i32], m: usize, width: usize, out: &mut [i32]) -> i32 {
    if n == 0
        || m == 0
        || width == 0
        || x.is_empty()
        || !x.len().is_multiple_of(n)
        || !rows.len().is_multiple_of(n)
    {
        return 1;
    }
    let (d, r) = (x.len() / n, rows.len() / n);
    let Some(span) = d.checked_mul(m).and_then(|v| v.checked_mul(width)) else {
        return 1;
    };
    let Some(total) = r.checked_mul(span) else {
        return 1;
    };
    if out.len() != total {
        return 1;
    }
    let inputs: Vec<usize> = (0..d).collect();
    let ranks = par::map(&inputs, |&k| dense_ranks(x, n, d, k));
    par::for_each_chunk(out, span, |t, part| {
        let mut start = crate::alloc::filled(n + 1, 0);
        let mut order = crate::alloc::filled(n, 0);
        let own = &rows[t * n..(t + 1) * n];
        for (ranks, by_input) in ranks.iter().zip(part.chunks_exact_mut(m * width)) {
            order_rows(own, ranks, &mut start, &mut order);
            for (c, class) in by_input.chunks_exact_mut(width).enumerate() {
                let from = c * n / m;
                for (p, place) in class.iter_mut().enumerate() {
                    *place = order[(from + p).min(n - 1)];
                }
            }
        }
    });
    0
}

/// The class of `v` between two of the ascending `edges`, or -1 outside.
fn bin_of(v: f64, edges: &[f64]) -> i32 {
    if !(0.0..=1.0).contains(&v) {
        return -1;
    }
    let last = edges.len() - 2;
    // The product can round to the next class, so the edges decide.
    let mut c = ((v * (last + 1) as f64) as usize).min(last);
    if v < edges[c] {
        c = c.checked_sub(1).expect("the first edge is 0");
    } else if c < last && v >= edges[c + 1] {
        c += 1;
    }
    c as i32
}

/// Puts each value of `u`, `(n, d)`, in the class between two of the ascending `edges`, of which
/// the first is 0 and the last 1. An edge starts a class, and 1 is in the last one. `out`,
/// `(d, n)`, receives the class, or -1 outside. Returns 0, or 1 when a size does not match.
pub fn bins(u: &[f64], n: usize, edges: &[f64], out: &mut [i32]) -> i32 {
    if n == 0 || edges.len() < 2 || !u.len().is_multiple_of(n) || out.len() != u.len() {
        return 1;
    }
    let d = u.len() / n;
    par::for_each_chunk(out, n, |k, part| {
        for (i, class) in part.iter_mut().enumerate() {
            *class = bin_of(u[i * d + k], edges);
        }
    });
    0
}
