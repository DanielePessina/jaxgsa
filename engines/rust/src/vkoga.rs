//! Greedy Gaussian-kernel surrogate (jaxgsa's VKOGA): cross-validation of its grid, the final fit,
//! and evaluation at many points.
//!
//! Centres are picked one at a time where the power function `1 - sum(V^2)` is largest, `V` being
//! the Newton basis. The power at a point only falls as centres are added. So a block of picks can
//! be made among the points with the largest power, until the best of them falls below the largest
//! one outside. Only then does the basis at the other points matter, and one matrix product brings
//! it up to date. The centres are those of the one-by-one rule, up to rounding.

use crate::blas::{cholesky, gram, multiply, solve, solve_vector, LOWER, NO_TRANS, TRANS};
use crate::kde::{Density, EXP_LIMIT};
use crate::par;
use crate::real::Real;
use crate::rows::sum_squares;

/// Relative diagonal shift of the normal matrix: jaxgsa's `_JITTER`.
const JITTER: f64 = 1e-8;
/// Most centres picked between two updates of the basis.
const PICKS: usize = 48;
/// Points among which a block of centres is picked.
const SHORTLIST: usize = 128;
/// Points evaluated together, before rounding up to whole groups.
const EVAL_ROWS: usize = 256;
/// The largest size that BLAS takes.
const MOST: usize = i32::MAX as usize;

/// Settings of one greedy sweep.
#[derive(Clone, Copy)]
pub struct Rule {
    pub gamma: f64,
    /// Most centres.
    pub cap: usize,
    pub tol_power: f64,
    pub tol_residual: f64,
}

/// Training data, one variable per row: `x` is `(d, n)`, `y` `(s, n)`. The first `train` points
/// are fitted, the others only evaluated.
struct Data<'a> {
    x: &'a [f64],
    y: &'a [f64],
    n: usize,
    s: usize,
    train: usize,
}

/// The first `m` of `picks` are the centres, in order. Row `k` of `v`, `(cap, n)`, is function `k`
/// of the Newton basis, and row `k` of `c`, `(cap, s)`, its coefficients.
struct Basis {
    picks: Vec<usize>,
    m: usize,
    v: Vec<f64>,
    c: Vec<f64>,
}

/// The training points during a sweep: the sum of the squared basis functions, the power, and
/// whether the point can still be picked.
struct Points {
    used: Vec<f64>,
    power: Vec<f64>,
    open: Vec<bool>,
}

/// `out[j] = exp(-gamma |a - points[:, j]|^2)` for `points` of shape `(d, n)`, `n = out.len()`.
#[inline]
fn kernel_row(points: &[f64], a: impl Iterator<Item = f64>, gamma: f64, out: &mut [f64]) {
    out.fill(0.0);
    for (row, c) in points.chunks_exact(out.len()).zip(a) {
        for (to, &p) in out.iter_mut().zip(row) {
            let e = p - c;
            *to = Real::mul_add(e, e, *to);
        }
    }
    for v in out {
        let u = gamma * *v;
        // Written so that NaN stays NaN; `min` would return the limit.
        *v = (-(if u > EXP_LIMIT { EXP_LIMIT } else { u })).exp_normal();
    }
}

/// The point `i` of the `(d, n)` matrix `x`.
fn point_at(x: &[f64], n: usize, i: usize) -> impl Iterator<Item = f64> + '_ {
    x.chunks_exact(n).map(move |row| row[i])
}

/// Whether points `i` and `j` of the `(d, n)` matrix `x` are equal.
fn same_point(x: &[f64], n: usize, i: usize, j: usize) -> bool {
    x.chunks_exact(n).all(|row| row[i] == row[j])
}

/// The open training points with the largest power, in index order, and the largest power left out.
fn shortlist(points: &Points) -> (Vec<usize>, f64) {
    let candidates = || (0..points.open.len()).filter(|&i| points.open[i]);
    let mut powers = crate::alloc::with_capacity(points.open.len());
    powers.extend(candidates().map(|i| points.power[i]));
    if powers.len() <= SHORTLIST {
        return (candidates().collect(), -1.0);
    }
    let at = powers.len() - SHORTLIST;
    let least = *powers.select_nth_unstable_by(at, f64::total_cmp).1;
    // Points above `least` always fit; those equal to it fill the rest in index order.
    let mut room = SHORTLIST - powers.iter().filter(|&&v| v > least).count();
    let mut list = Vec::with_capacity(SHORTLIST);
    let mut bound: f64 = -1.0;
    for i in candidates() {
        let power = points.power[i];
        if power > least {
            list.push(i);
        } else if power == least && room > 0 {
            list.push(i);
            room -= 1;
        } else {
            bound = bound.max(power);
        }
    }
    (list, bound)
}

/// The largest residual norm of a slice over its scale after the first `m` centres, and that
/// slice, whose residual replaces `r`.
fn worst_slice(g: &Data, basis: &Basis, m: usize, scale: &[f64], r: &mut [f64]) -> (f64, usize) {
    let (n, s) = (g.n, g.s);
    let mut all = crate::alloc::copied(g.y);
    multiply(
        TRANS, NO_TRANS, s, g.train, m, -1.0, &basis.c, s, &basis.v, n, 1.0, &mut all, n,
    );
    let (mut most, mut at) = (-1.0, 0);
    for (t, (row, scale)) in all.chunks_exact(n).zip(scale).enumerate() {
        let size = sum_squares(&row[..g.train], 0.0).sqrt() / scale;
        if size > most {
            most = size;
            at = t;
        }
    }
    r.copy_from_slice(&all[at * n..at * n + g.train]);
    (most, at)
}

/// Picks up to `room` centres among the points `list` until the largest power falls to `bound`,
/// the largest outside the list. Adds the picks to `basis.picks` and fills row `b` of `lower`,
/// `(room, m + room)`, with the basis values of pick `b`. Returns the number of picks and whether
/// the power tolerance was met.
fn pick_block(
    g: &Data,
    rule: Rule,
    basis: &mut Basis,
    points: &Points,
    room: usize,
    (list, bound): (&[usize], f64),
    lower: &mut [f64],
) -> (usize, bool) {
    let (n, m, q) = (g.n, basis.m, list.len());
    // The shortlist's part of the basis, with room for the new functions.
    let mut u = crate::alloc::filled((m + room) * q, 0.0);
    for (to, row) in u.chunks_exact_mut(q).zip(basis.v.chunks_exact(n)).take(m) {
        for (to, &i) in to.iter_mut().zip(list) {
            *to = row[i];
        }
    }
    let near: Vec<f64> =
        g.x.chunks_exact(n)
            .flat_map(|row| list.iter().map(|&i| row[i]))
            .collect();
    let mut left: Vec<f64> = list.iter().map(|&i| points.power[i]).collect();
    let mut sums: Vec<f64> = list.iter().map(|&i| points.used[i]).collect();
    let mut live = crate::alloc::filled(q, true);
    let mut column = crate::alloc::filled(q, 0.0);
    for (b, lower) in lower.chunks_exact_mut(m + room).enumerate() {
        let mut best = None;
        for j in 0..q {
            if live[j] && best.is_none_or(|at| left[j] > left[at]) {
                best = Some(j);
            }
        }
        let Some(at) = best.filter(|&at| b == 0 || left[at] > bound || left[at].is_nan()) else {
            return (b, false);
        };
        if left[at].max(0.0).sqrt() <= rule.tol_power {
            return (b, true);
        }
        let root = left[at].max(f64::EPSILON).sqrt();
        let have = m + b;
        for (to, row) in lower.iter_mut().zip(u.chunks_exact(q)).take(have) {
            *to = row[at];
        }
        kernel_row(&near, point_at(&near, q, at), rule.gamma, &mut column);
        for (j, live) in live.iter_mut().enumerate() {
            if column[j] == 1.0 && same_point(&near, q, at, j) {
                *live = false;
            }
        }
        if have > 0 {
            multiply(
                NO_TRANS,
                NO_TRANS,
                1,
                q,
                have,
                -1.0,
                lower,
                have,
                &u,
                q,
                1.0,
                &mut column,
                q,
            );
        }
        let fresh = &mut u[have * q..(have + 1) * q];
        for j in 0..q {
            let e = column[j] / root;
            fresh[j] = e;
            sums[j] += e * e;
            // Summed first, like jaxgsa: at many points the power is 1 to within a few roundings.
            left[j] = 1.0 - sums[j];
        }
        fresh[at] = root;
        lower[have] = root;
        basis.picks.push(list[at]);
    }
    (room, false)
}

/// Adds the functions of the `b` picks after the first `m` to the basis, at all points, and their
/// coefficients. `lower` comes from [`pick_block`], with rows of length `wide`. Closes the points
/// that are picked. `basis.m` stays as it is.
fn extend(
    g: &Data,
    rule: Rule,
    basis: &mut Basis,
    b: usize,
    lower: &[f64],
    wide: usize,
    open: &mut [bool],
) {
    let (n, s, m) = (g.n, g.s, basis.m);
    let picks = &basis.picks[m..m + b];
    let (v, fresh) = basis.v.split_at_mut(m * n);
    let fresh = &mut fresh[..b * n];
    // The new functions at all points: L new = K - (old part).
    for (&i, row) in picks.iter().zip(fresh.chunks_exact_mut(n)) {
        kernel_row(g.x, point_at(g.x, n, i), rule.gamma, row);
        open[i] = false;
        // The kernel is 1 at a copy.
        for (k, open) in open.iter_mut().enumerate() {
            if row[k] == 1.0 && same_point(g.x, n, i, k) {
                *open = false;
            }
        }
    }
    if m > 0 {
        multiply(
            NO_TRANS, NO_TRANS, b, n, m, -1.0, lower, wide, v, n, 1.0, fresh, n,
        );
    }
    let mut l = crate::alloc::filled(b * b, 0.0);
    for j in 0..b {
        l[j * b..j * b + j + 1].copy_from_slice(&lower[j * wide + m..j * wide + m + j + 1]);
    }
    solve(LOWER, NO_TRANS, &l, b, fresh, n);
    // At its own centres the basis is triangular.
    for (&i, l) in picks.iter().zip(l.chunks_exact(b)) {
        for (row, &value) in fresh.chunks_exact_mut(n).zip(l) {
            row[i] = value;
        }
    }
    let (c, part) = basis.c.split_at_mut(m * s);
    let part = &mut part[..b * s];
    for (&i, row) in picks.iter().zip(part.chunks_exact_mut(s)) {
        for (to, y) in row.iter_mut().zip(point_at(g.y, n, i)) {
            *to = y;
        }
    }
    if m > 0 {
        multiply(
            NO_TRANS, NO_TRANS, b, s, m, -1.0, lower, wide, c, s, 1.0, part, s,
        );
    }
    solve(LOWER, NO_TRANS, &l, b, part, s);
}

/// Picks the centres of `g` and builds the basis at all its points.
fn greedy(g: &Data, rule: Rule) -> Basis {
    let (n, nt, s) = (g.n, g.train, g.s);
    let cap = rule.cap.min(n);
    let mut basis = Basis {
        picks: Vec::new(),
        m: 0,
        v: Vec::new(),
        c: Vec::new(),
    };
    let norms: Vec<f64> =
        g.y.chunks_exact(n)
            .map(|y| sum_squares(&y[..nt], 0.0).sqrt())
            .collect();
    // A residual relative to such a norm means nothing: no centres, as in jaxgsa.
    if !norms.iter().all(|&v| v < f64::INFINITY) {
        return basis;
    }
    // Only an output of zeros has a relative residual of 0 before the first centre.
    let mut w = norms.iter().position(|&v| v > 0.0).unwrap_or(0);
    let worst = if norms.iter().any(|&v| v > 0.0) {
        1.0
    } else {
        0.0
    };
    if !matches!(
        worst.partial_cmp(&rule.tol_residual),
        Some(std::cmp::Ordering::Greater)
    ) {
        return basis;
    }
    let scale: Vec<f64> = norms
        .iter()
        .map(|&v| if v > 0.0 { v } else { 1.0 })
        .collect();
    basis.v = crate::alloc::filled(cap * n, 0.0);
    basis.c = crate::alloc::filled(cap * s, 0.0);
    // The residual of the slice `w`.
    let mut r = crate::alloc::copied(&g.y[w * n..w * n + nt]);
    let mut points = Points {
        used: crate::alloc::filled(nt, 0.0),
        power: crate::alloc::filled(nt, 1.0),
        open: crate::alloc::filled(nt, true),
    };
    while basis.m < cap {
        let m = basis.m;
        let (list, bound) = shortlist(&points);
        if list.is_empty() {
            break;
        }
        let room = PICKS.min(cap - m);
        let wide = m + room;
        let mut lower = crate::alloc::filled(room * wide, 0.0);
        let (b, last) = pick_block(
            g,
            rule,
            &mut basis,
            &points,
            room,
            (&list, bound),
            &mut lower,
        );
        if b == 0 {
            break;
        }
        extend(g, rule, &mut basis, b, &lower, wide, &mut points.open);
        // The residual rule may have been met inside the block.
        let (mut kept, mut done) = (b, last);
        for k in m..m + b {
            let by = basis.c[k * s + w];
            let row = &basis.v[k * n..k * n + nt];
            for ((r, used), &f) in r.iter_mut().zip(&mut points.used).zip(row) {
                *r -= by * f;
                *used += f * f;
            }
            if sum_squares(&r, 0.0).sqrt() / scale[w] > rule.tol_residual {
                continue;
            }
            let (most, slice) = worst_slice(g, &basis, k + 1, &scale, &mut r);
            w = slice;
            if most <= rule.tol_residual {
                kept = k + 1 - m;
                done = true;
                break;
            }
        }
        basis.m += kept;
        if done {
            break;
        }
        for (power, used) in points.power.iter_mut().zip(&points.used) {
            *power = 1.0 - used;
        }
    }
    basis
}

/// `V V'` over the training points, lower triangle, and `V Y'`, `(m, s)`.
fn normal_matrices(g: &Data, basis: &Basis) -> (Vec<f64>, Vec<f64>) {
    let (m, n, s) = (basis.m, g.n, g.s);
    let mut a = crate::alloc::filled(m * m, 0.0);
    let mut rhs = crate::alloc::filled(m * s, 0.0);
    gram(NO_TRANS, m, g.train, 1.0, &basis.v, n, 0.0, &mut a, m);
    multiply(
        NO_TRANS, TRANS, m, s, g.train, 1.0, &basis.v, n, g.y, n, 0.0, &mut rhs, s,
    );
    (a, rhs)
}

/// `l = a + shift 1` factored, for a shift from `ridge`, and the solution of `l l' beta = rhs`,
/// `(m, s)`. False when it fails.
fn ridge_solve(
    (a, rhs): (&[f64], &[f64]),
    (m, s): (usize, usize),
    ridge: f64,
    l: &mut [f64],
    beta: &mut [f64],
) -> bool {
    let trace: f64 = a.iter().step_by(m + 1).map(|v| v + ridge).sum();
    let shift = ridge + JITTER * trace / m as f64;
    l.copy_from_slice(a);
    for v in l.iter_mut().step_by(m + 1) {
        *v += shift;
    }
    if !cholesky(l, m) {
        return false;
    }
    beta.copy_from_slice(rhs);
    for trans in [NO_TRANS, TRANS] {
        if s == 1 {
            solve_vector(LOWER, trans, l, m, beta);
        } else {
            solve(LOWER, trans, l, m, beta, s);
        }
    }
    true
}

/// Held-out squared errors of one fold for every ridge and slice: `out` is `(ridges, s)`.
fn fold_errors(g: &Data, rule: Rule, ridges: &[f64], out: &mut [f64]) {
    let basis = greedy(g, rule);
    let (m, n, s) = (basis.m, g.n, g.s);
    let held = n - g.train;
    if m == 0 {
        for out in out.chunks_exact_mut(s) {
            for (to, y) in out.iter_mut().zip(g.y.chunks_exact(n)) {
                *to = sum_squares(&y[g.train..], 0.0);
            }
        }
        return;
    }
    let (a, rhs) = normal_matrices(g, &basis);
    let mut l = crate::alloc::filled(m * m, 0.0);
    let mut beta = crate::alloc::filled(m * s, 0.0);
    let mut error = crate::alloc::filled(held * s, 0.0);
    for (&ridge, out) in ridges.iter().zip(out.chunks_exact_mut(s)) {
        if !ridge_solve((&a, &rhs), (m, s), ridge, &mut l, &mut beta) {
            out.fill(f64::NAN);
            continue;
        }
        for (i, row) in error.chunks_exact_mut(s).enumerate() {
            for (to, y) in row.iter_mut().zip(point_at(g.y, n, g.train + i)) {
                *to = y;
            }
        }
        let v = &basis.v[g.train..];
        multiply(
            TRANS, NO_TRANS, held, s, m, -1.0, v, n, &beta, s, 1.0, &mut error, s,
        );
        out.fill(0.0);
        for row in error.chunks_exact(s) {
            for (to, e) in out.iter_mut().zip(row) {
                *to += e * e;
            }
        }
    }
}

/// The columns `order` of `x`, which has rows of length `n`.
fn take_columns(x: &[f64], n: usize, order: &[usize]) -> Vec<f64> {
    let mut out = crate::alloc::with_capacity(x.len());
    for row in x.chunks_exact(n) {
        out.extend(order.iter().map(|&i| row[i]));
    }
    out
}

/// The numbers of inputs and outputs of the training data, or `None` when a size does not fit.
fn data_sizes(x: &[f64], y: &[f64], n: usize, cap: usize) -> Option<(usize, usize)> {
    if !(2..=MOST).contains(&n)
        || cap == 0
        || x.is_empty()
        || y.is_empty()
        || !x.len().is_multiple_of(n)
        || !y.len().is_multiple_of(n)
        || y.len() / n > MOST
    {
        return None;
    }
    cap.min(n).checked_mul(n)?;
    Some((x.len() / n, y.len() / n))
}

/// Held-out squared errors, `(gammas, folds, ridges, s)`. `x` is `(d, n)` and `y` `(s, n)`; `fold`
/// is the fold of each point. `rule` is that of every fit, except for its `gamma`. At most
/// `workers` folds are in memory at a time. Returns 0, or 1 when a size does not match.
#[allow(clippy::too_many_arguments)]
pub fn vkoga_cv(
    x: &[f64],
    y: &[f64],
    fold: &[i32],
    gammas: &[f64],
    ridges: &[f64],
    folds: usize,
    workers: usize,
    rule: Rule,
    out: &mut [f64],
) -> i32 {
    let n = fold.len();
    let Some((_, s)) = data_sizes(x, y, n, rule.cap) else {
        return 1;
    };
    // A fold number is an i32, so `folds` must fit in one.
    if !(2..=MOST).contains(&folds) || workers == 0 || ridges.is_empty() {
        return 1;
    }
    let Some(part) = ridges.len().checked_mul(s) else {
        return 1;
    };
    let jobs = gammas.len().checked_mul(folds);
    if jobs.and_then(|v| v.checked_mul(part)) != Some(out.len()) {
        return 1;
    }
    let batch = workers.saturating_mul(part);
    for (b, out) in out.chunks_mut(batch).enumerate() {
        par::for_each_chunk(out, part, |t, out| {
            let job = b * workers + t;
            let hold = (job % folds) as i32;
            // The fitted points first, then the others, each in their order.
            let mut order = crate::alloc::with_capacity(n);
            order.extend((0..n).filter(|&i| fold[i] != hold));
            let train = order.len();
            order.extend((0..n).filter(|&i| fold[i] == hold));
            let data = Data {
                x: &take_columns(x, n, &order),
                y: &take_columns(y, n, &order),
                n,
                s,
                train,
            };
            let rule = Rule {
                gamma: gammas[job / folds],
                ..rule
            };
            fold_errors(&data, rule, ridges, out);
        });
    }
    0
}

/// Fits all `n` points: `picks` receives the centres (`rule.cap` long, -1 past the last) and
/// `coef`, `(cap, s)`, their coefficients, NaN when the solve fails. Returns 0, or 1 when a size
/// does not match.
pub fn vkoga_fit(
    x: &[f64],
    y: &[f64],
    n: usize,
    ridge: f64,
    rule: Rule,
    picks: &mut [i32],
    coef: &mut [f64],
) -> i32 {
    let Some((_, s)) = data_sizes(x, y, n, rule.cap) else {
        return 1;
    };
    if picks.len() != rule.cap || rule.cap.checked_mul(s) != Some(coef.len()) {
        return 1;
    }
    picks.fill(-1);
    coef.fill(0.0);
    let g = Data {
        x,
        y,
        n,
        s,
        train: n,
    };
    let basis = greedy(&g, rule);
    let m = basis.m;
    if m == 0 {
        return 0;
    }
    for (to, &i) in picks.iter_mut().zip(&basis.picks[..m]) {
        *to = i as i32;
    }
    let (a, rhs) = normal_matrices(&g, &basis);
    let mut l = crate::alloc::filled(m * m, 0.0);
    let own = &mut coef[..m * s];
    if !ridge_solve((&a, &rhs), (m, s), ridge, &mut l, own) {
        coef.fill(f64::NAN);
        return 0;
    }
    // From the Newton basis to the kernels at the centres. The solve reads the lower triangle.
    for (&i, row) in basis.picks.iter().zip(l.chunks_exact_mut(m)) {
        for (to, v) in row.iter_mut().zip(point_at(&basis.v, n, i)) {
            *to = v;
        }
    }
    solve(LOWER, TRANS, &l, m, own, s);
    0
}

/// The surrogate at the rows of `u`, `(rows, d)`, or its mean over consecutive groups of `group`
/// rows: `out` is `(rows / group, s)`. `centres` is `(d, m)`, `coef` `(m, s)`, `mean` `(s)`.
/// Returns 0, or 1 when a size does not match.
#[allow(clippy::too_many_arguments)]
pub fn vkoga_eval(
    u: &[f64],
    centres: &[f64],
    coef: &[f64],
    mean: &[f64],
    d: usize,
    group: usize,
    gamma: f64,
    out: &mut [f64],
) -> i32 {
    let s = mean.len();
    if d == 0
        || s == 0
        || s > MOST
        || group == 0
        || !u.len().is_multiple_of(d)
        || !centres.len().is_multiple_of(d)
    {
        return 1;
    }
    let (m, rows) = (centres.len() / d, u.len() / d);
    if m == 0
        || m > MOST
        || !rows.is_multiple_of(group)
        || m.checked_mul(s) != Some(coef.len())
        || (rows / group).checked_mul(s) != Some(out.len())
    {
        return 1;
    }
    let blocks = (EVAL_ROWS / group).max(1);
    let evaluate = |t: usize, part: &mut [f64]| {
        let have = part.len() / s;
        let mut k = crate::alloc::filled(have * m, 0.0);
        let mut one = crate::alloc::filled(m, 0.0);
        let points = u[t * blocks * group * d..].chunks_exact(d);
        for (i, point) in points.take(have * group).enumerate() {
            let sums = &mut k[i / group * m..(i / group + 1) * m];
            kernel_row(centres, point.iter().copied(), gamma, &mut one);
            for (to, v) in sums.iter_mut().zip(&one) {
                *to += v;
            }
        }
        for row in part.chunks_exact_mut(s) {
            row.copy_from_slice(mean);
        }
        let share = 1.0 / group as f64;
        multiply(
            NO_TRANS, NO_TRANS, have, s, m, share, &k, m, coef, s, 1.0, part, s,
        );
    };
    // One block needs no other thread.
    if (1..=blocks).contains(&(rows / group)) {
        evaluate(0, out);
    } else {
        par::for_each_chunk(out, blocks.saturating_mul(s), evaluate);
    }
    0
}
