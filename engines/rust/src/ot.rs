//! Entropic optimal transport of a point cloud onto each class of a partition: jaxgsa's Sinkhorn
//! solver.
//!
//! The first iterations and the stopping rule are jaxgsa's. The plan matrix is built once, and the
//! updates are kept as factors on its rows and columns until one of them grows too large. After
//! `WARM` iterations, Newton steps on the class side take over: they need about ten where the plain
//! iteration needs hundreds. If they stall, the problem is solved for a large `epsilon` first and
//! then for smaller ones, each from the solution before. Where Newton steps make no progress, the
//! plain iteration, which always converges, goes on alone.

use crate::blas::{cholesky, gram, multiply, solve, times_vector, LOWER, NO_TRANS, TRANS};
use crate::kde::{Density, EXP_LIMIT};
use crate::par;
use crate::rows::{sum_of, sum_squares};

/// Iterations between two tests of the stopping rule: jaxgsa's `_CHECK_EVERY`.
const CHECK_EVERY: usize = 10;
/// Largest factor on a row or column of the plan, `exp(177)`, before the plan is built again.
const FACTOR: f64 = 7.5e76;
/// Plain iterations before the first Newton step.
const WARM: usize = 20;
/// Iterations after which the solver turns to a decreasing `epsilon`.
const PATIENCE: usize = 60;
/// Largest `cost / (scale epsilon)` of the first, easy problem, and the factor between two problems.
const EASY: f64 = 50.0;
const SHRINK: f64 = 4.0;
/// Error at which a problem before the last one is solved well enough.
const ROUGH: f64 = 1e-3;
/// Newton steps in a row that may fail to halve the best error before the plain iteration takes
/// over.
const STALLED: usize = 30;
/// Largest class that gets Newton steps, whose cost grows with the square of its size.
const NEWTON: usize = 1024;
/// Longest Newton step in `ln v`. Two of them stay inside `FACTOR`.
const LONGEST: f64 = 80.0;
/// Clouds with more coordinates than this get their distances from a matrix product.
const DIRECT: usize = 16;
/// Largest size that BLAS takes.
const MOST: usize = i32::MAX as usize;

/// One transport problem: `n` points onto `q` class members. `s` is `-cost / (scale epsilon)`,
/// `(q, n)`.
struct Transport {
    n: usize,
    q: usize,
    s: Vec<f64>,
}

/// The potentials of a problem, `plan = exp(f + s + g)`, `(q, n)`, and factors `u` and `v` on the
/// points and class members that the potentials lack. `y = plan u`.
struct State {
    f: Vec<f64>,
    g: Vec<f64>,
    plan: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    y: Vec<f64>,
}

/// `to[j] = exp(from[j] + by[j] + shift)`, at least the smallest normal number.
#[inline]
fn exp_sum(from: &[f64], by: &[f64], shift: f64, to: &mut [f64]) {
    for ((to, a), b) in to.iter_mut().zip(from).zip(by) {
        *to = (a + b + shift).max(-EXP_LIMIT).exp_normal();
    }
}

/// Builds the plan from the potentials and sets the factors to 1.
fn rebuild(t: &Transport, w: &mut State) {
    let rows = t.s.chunks_exact(t.n).zip(w.plan.chunks_exact_mut(t.n));
    for ((s, plan), &g) in rows.zip(&w.g) {
        exp_sum(s, &w.f, g, plan);
    }
    w.u.fill(1.0);
    w.v.fill(1.0);
    times_vector(t.q, t.n, &w.plan, &w.u, &mut w.y);
}

/// Moves the factors into the potentials.
fn absorb(w: &mut State) {
    for (f, u) in w.f.iter_mut().zip(&w.u) {
        *f += u.ln();
    }
    for (g, v) in w.g.iter_mut().zip(&w.v) {
        *g += v.ln();
    }
}

/// One iteration on the potentials: first the class side, then the cloud side.
fn log_step(t: &Transport, w: &mut State) {
    let n = t.n;
    let mut part = crate::alloc::filled(n, 0.0);
    let mut most = crate::alloc::filled(n, f64::NEG_INFINITY);
    for (row, g) in t.s.chunks_exact(n).zip(&mut w.g) {
        let sums = row.iter().zip(&w.f).map(|(s, f)| s + f);
        let top = sums.fold(f64::NEG_INFINITY, f64::max);
        exp_sum(row, &w.f, -top, &mut part);
        *g = -(t.q as f64).ln() - top - sum_of(&part).ln();
        for (most, s) in most.iter_mut().zip(row) {
            *most = most.max(s + *g);
        }
    }
    for (f, most) in w.f.iter_mut().zip(&most) {
        *f = -most;
    }
    let mut sums = crate::alloc::filled(n, 0.0);
    for (row, &g) in t.s.chunks_exact(n).zip(&w.g) {
        exp_sum(row, &w.f, g, &mut part);
        for (sum, v) in sums.iter_mut().zip(&part) {
            *sum += v;
        }
    }
    for (f, sum) in w.f.iter_mut().zip(&sums) {
        *f = *f - (n as f64).ln() - sum.ln();
    }
}

/// `y = plan' v`, one value per point of the cloud. Accelerate spreads this product over threads of
/// its own, beside those of the pool, and still takes longer than this loop over four rows at a
/// time.
fn onto_cloud(plan: &[f64], v: &[f64], y: &mut [f64]) {
    let n = y.len();
    y.fill(0.0);
    let (fours, rest) = v.as_chunks::<4>();
    let (many, few) = plan.split_at(4 * n * fours.len());
    for (rows, v) in many.chunks_exact(4 * n).zip(fours) {
        let (ab, cd) = rows.split_at(2 * n);
        let ((a, b), (c, d)) = (ab.split_at(n), cd.split_at(n));
        for ((((y, a), b), c), d) in y.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            let s = v[1].mul_add(*b, v[0].mul_add(*a, *y));
            *y = v[3].mul_add(*d, v[2].mul_add(*c, s));
        }
    }
    for (row, &v) in few.chunks_exact(n).zip(rest) {
        for (y, p) in y.iter_mut().zip(row) {
            *y += v * p;
        }
    }
}

/// Whether every factor is in the range that keeps its products accurate. False for NaN.
fn tame(x: &[f64]) -> bool {
    x.iter()
        .fold(true, |fine, &v| fine & (v < FACTOR) & (v > 1.0 / FACTOR))
}

/// The value a Newton step has to raise: `sum(b ln v) + sum(a ln u)`, `u` following from `v`.
fn dual(a: f64, u: &[f64], b: f64, v: &[f64]) -> f64 {
    let logs = |x: &[f64]| x.iter().map(|v| v.ln()).sum::<f64>();
    a * logs(u) + b * logs(v)
}

/// The L1 error of the class weights, `sum |v y - 1 / q|`.
fn error_of(v: &[f64], y: &[f64]) -> f64 {
    let b = 1.0 / v.len() as f64;
    v.iter().zip(y).map(|(v, y)| (v * y - b).abs()).sum()
}

/// Work space of the Newton steps, and the damping that carries over from one to the next.
struct Newton {
    damping: f64,
    /// The scaled plan, `(q, n)`.
    part: Vec<f64>,
    /// The Hessian and its Cholesky factor, `(q, q)`.
    h: Vec<f64>,
    l: Vec<f64>,
    slope: Vec<f64>,
    step: Vec<f64>,
    /// The factors that a step leads to.
    u: Vec<f64>,
    v: Vec<f64>,
    y: Vec<f64>,
}

impl Newton {
    fn new(n: usize, q: usize) -> Self {
        Self {
            damping: 0.0,
            part: crate::alloc::filled(n * q, 0.0),
            h: crate::alloc::filled(q * q, 0.0),
            l: crate::alloc::filled(q * q, 0.0),
            slope: crate::alloc::filled(q, 0.0),
            step: crate::alloc::filled(q, 0.0),
            u: crate::alloc::filled(n, 0.0),
            v: crate::alloc::filled(q, 0.0),
            y: crate::alloc::filled(q, 0.0),
        }
    }

    /// One Newton step on `ln v`, damped more and more until it helps. `u` and `y = plan u` follow
    /// `v`.
    ///
    /// For a small `epsilon` or clustered points the problem nearly splits into parts, and undamped
    /// steps that shift mass between them are far too long. Returns false and leaves `w` as it is
    /// when no step helps.
    fn advance(&mut self, w: &mut State) -> bool {
        let (n, q) = (w.u.len(), w.v.len());
        let (a, b) = (1.0 / n as f64, 1.0 / q as f64);
        let error = error_of(&w.v, &w.y);
        let rows = self.part.chunks_exact_mut(n).zip(w.plan.chunks_exact(n));
        for ((part, plan), v) in rows.zip(&w.v) {
            let by = v / a.sqrt();
            for ((part, p), u) in part.iter_mut().zip(plan).zip(&w.u) {
                *part = by * p * u;
            }
        }
        // Adding a constant to ln v changes nothing. The constant matrix b^2 makes that direction
        // regular.
        self.h.fill(b * b);
        for k in 0..q {
            let mass = w.v[k] * w.y[k];
            self.h[k * q + k] += mass;
            self.slope[k] = b - mass;
        }
        gram(NO_TRANS, q, n, -1.0, &self.part, n, 1.0, &mut self.h, q);
        let from = dual(a, &w.u, b, &w.v);
        for _ in 0..16 {
            self.l.copy_from_slice(&self.h);
            for k in 0..q {
                self.l[k * q + k] += self.damping * b;
            }
            if cholesky(&mut self.l, q) {
                self.step.copy_from_slice(&self.slope);
                solve(LOWER, NO_TRANS, &self.l, q, &mut self.step, 1);
                solve(LOWER, TRANS, &self.l, q, &mut self.step, 1);
                let (mut rise, mut most) = (0.0, 0.0_f64);
                for (slope, step) in self.slope.iter().zip(&self.step) {
                    rise += slope * step;
                    most = most.max(step.abs());
                }
                let size = (LONGEST / most).min(1.0);
                for ((to, v), step) in self.v.iter_mut().zip(&w.v).zip(&self.step) {
                    *to = v * (size * step).exp();
                }
                onto_cloud(&w.plan, &self.v, &mut self.u);
                for u in &mut self.u {
                    *u = a / *u;
                }
                times_vector(q, n, &w.plan, &self.u, &mut self.y);
                // Close to the solution the rise drowns in rounding, and the error decides. Farther
                // away a smaller error with a lower dual can lead back to where the steps came
                // from, without end.
                if tame(&self.u)
                    && tame(&self.v)
                    && (dual(a, &self.u, b, &self.v) > from + 1e-3 * size * rise
                        || (error < ROUGH && error_of(&self.v, &self.y) < 0.5 * error))
                {
                    std::mem::swap(&mut w.u, &mut self.u);
                    std::mem::swap(&mut w.v, &mut self.v);
                    std::mem::swap(&mut w.y, &mut self.y);
                    self.damping = if self.damping < 1e-13 {
                        0.0
                    } else {
                        0.05 * self.damping
                    };
                    return true;
                }
            }
            self.damping = (20.0 * self.damping).clamp(1e-13, 1e8);
        }
        false
    }
}

/// Iterates until the error is at most `tol` or `last` iterations are done, counted from `first`,
/// with Newton steps from iteration `warm` on. Returns the number of iterations done and the error.
fn iterate(
    t: &Transport,
    w: &mut State,
    first: usize,
    warm: usize,
    last: usize,
    tol: f64,
) -> (usize, f64) {
    let (n, q) = (t.n, t.q);
    let (a, b) = (1.0 / n as f64, 1.0 / q as f64);
    let mut done = first;
    let mut error = f64::INFINITY;
    let (mut best, mut stalled) = (f64::INFINITY, 0);
    let mut newton: Option<Newton> = None;
    // Whether the plan was built after the last iteration.
    let mut new = true;
    while error > tol && done < last {
        if done >= warm
            && stalled < STALLED
            && q <= NEWTON
            && newton.get_or_insert_with(|| Newton::new(n, q)).advance(w)
        {
            done += 1;
            error = error_of(&w.v, &w.y);
            stalled += 1;
            if error < 0.5 * best {
                best = error;
                stalled = 0;
            }
            let most = w.v.iter().fold(0.0_f64, |most, v| most.max(v.ln().abs()));
            new = error > tol && most > LONGEST;
            if new {
                absorb(w);
                rebuild(t, w);
            }
            continue;
        }
        let stop = ((done / CHECK_EVERY + 1) * CHECK_EVERY).min(last);
        let (u, v) = (crate::alloc::copied(&w.u), crate::alloc::copied(&w.v));
        for _ in done..stop {
            for (v, y) in w.v.iter_mut().zip(&w.y) {
                *v = b / y;
            }
            onto_cloud(&w.plan, &w.v, &mut w.u);
            for u in &mut w.u {
                *u = a / *u;
            }
            times_vector(q, n, &w.plan, &w.u, &mut w.y);
        }
        if tame(&w.u) && tame(&w.v) {
            new = false;
        } else if new {
            // Too large within one block: these steps work on logarithms.
            for _ in done..stop {
                log_step(t, w);
            }
            rebuild(t, w);
        } else {
            w.u = u;
            w.v = v;
            absorb(w);
            rebuild(t, w);
            new = true;
            continue;
        }
        error = error_of(&w.v, &w.y);
        done = stop;
    }
    (done, error)
}

/// Solves the problem for a large `epsilon` and then for smaller ones down to its own. Returns the
/// last error.
fn shrink(t: &Transport, w: &mut State, first: usize, last: usize, tol: f64) -> f64 {
    let most = t.s.iter().fold(0.0_f64, |most, s| most.max(-s));
    // `epsilon` is so small that a cost over it is not a number the machine has.
    if most == f64::INFINITY {
        return f64::INFINITY;
    }
    let mut by = (most / EASY).max(1.0);
    let mut done = first;
    w.f.fill(0.0);
    let mut easy = Transport {
        n: t.n,
        q: t.q,
        s: crate::alloc::filled(t.s.len(), 0.0),
    };
    let left = -(t.n as f64).ln();
    let right = -(t.q as f64).ln();
    loop {
        let scale = 1.0 / by;
        for (to, s) in easy.s.iter_mut().zip(&t.s) {
            *to = scale * s;
        }
        log_step(&easy, w);
        rebuild(&easy, w);
        let goal = if by > 1.0 { ROUGH } else { tol };
        let (count, error) = iterate(&easy, w, done, done, last, goal);
        done = count;
        if by == 1.0 {
            return if error < f64::INFINITY {
                error
            } else {
                error_of(&w.v, &w.y)
            };
        }
        // The potentials without the weights grow like 1 / epsilon.
        absorb(w);
        let next = (by / SHRINK).max(1.0);
        for f in &mut w.f {
            *f = left + (*f - left) * by / next;
        }
        for g in &mut w.g {
            *g = right + (*g - right) * by / next;
        }
        by = next;
    }
}

/// Runs the solver and returns the transport cost over `scale epsilon`, and the last error.
fn sinkhorn(t: &Transport, max_iter: usize, tol: f64) -> (f64, f64) {
    let (n, q) = (t.n, t.q);
    let mut w = State {
        f: crate::alloc::filled(n, 0.0),
        g: crate::alloc::filled(q, 0.0),
        plan: crate::alloc::filled(n * q, 0.0),
        u: crate::alloc::filled(n, 1.0),
        v: crate::alloc::filled(q, 1.0),
        y: crate::alloc::filled(q, 0.0),
    };
    // The raw kernel can vanish in a whole column, so the first iteration works on logarithms.
    log_step(t, &mut w);
    rebuild(t, &mut w);
    let mut error = error_of(&w.v, &w.y);
    if max_iter > 1 {
        let patience = if q <= NEWTON {
            PATIENCE.min(max_iter)
        } else {
            max_iter
        };
        let (done, last) = iterate(t, &mut w, 1, WARM, patience, tol);
        error = last;
        if last > tol && done < max_iter {
            absorb(&mut w);
            let (f, g) = (crate::alloc::copied(&w.f), crate::alloc::copied(&w.g));
            let again = shrink(t, &mut w, done, max_iter, tol);
            if again < last {
                error = again;
            } else {
                // Too few iterations were left for the new start: go back to the better plan.
                w.f = f;
                w.g = g;
                rebuild(t, &mut w);
                error = error_of(&w.v, &w.y);
            }
        }
    }
    let mut cost = 0.0;
    let mut part = crate::alloc::filled(n, 0.0);
    let rows = w.plan.chunks_exact(n).zip(t.s.chunks_exact(n));
    for ((plan, s), v) in rows.zip(&w.v) {
        for (((part, u), p), s) in part.iter_mut().zip(&w.u).zip(plan).zip(s) {
            *part = u * p * s;
        }
        cost -= v * sum_of(&part);
    }
    (cost, error)
}

/// The power of two that brings `most` to about 1, and its inverse. 1 for infinity.
fn unit_of(most: f64) -> (f64, f64) {
    if most == f64::INFINITY {
        return (1.0, 1.0);
    }
    let up = (2046 - (most.to_bits() >> 52).min(2045)).min(2045);
    (f64::from_bits(up << 52), f64::from_bits((2046 - up) << 52))
}

/// Fills `to` with one coordinate times `factor`, with a mean of zero, and with `standardize`
/// divided by its standard deviation. A coordinate without variance is not divided.
fn centred_coordinate(row: &[f64], factor: f64, standardize: bool, to: &mut [f64]) {
    let n = row.len() as f64;
    for (to, v) in to.iter_mut().zip(row) {
        *to = factor * v;
    }
    let mean = sum_of(to) / n;
    let mut width = 1.0;
    if standardize {
        width = (sum_squares(to, mean) / n).sqrt();
        if width == 0.0 {
            width = 1.0;
        }
    }
    for v in to {
        *v = (*v - mean) / width;
    }
}

/// The points of one replicate times `unit`, one coordinate per row, and `back = 1 / unit`. `norms`
/// holds their squared lengths and `scale` twice their total variance.
struct Cloud {
    z: Vec<f64>,
    norms: Vec<f64>,
    scale: f64,
    unit: f64,
    back: f64,
}

/// The points `rows` of the centred `sample`, `(e, n)`.
fn cloud_of(sample: &[f64], rows: &[i32]) -> Cloud {
    let n = rows.len();
    let mut z = crate::alloc::with_capacity(sample.len());
    for coordinate in sample.chunks_exact(n) {
        z.extend(rows.iter().map(|&i| coordinate[i as usize]));
    }
    // With values around 1, no square and no cost over epsilon leaves the range of the numbers.
    let (unit, back) = unit_of(z.iter().fold(0.0_f64, |most, v| most.max(v.abs())));
    let mut norms = crate::alloc::filled(n, 0.0);
    let mut scale = 0.0;
    for row in z.chunks_exact_mut(n) {
        for (v, norm) in row.iter_mut().zip(&mut norms) {
            *v *= unit;
            *norm += *v * *v;
        }
        // The variance of equal values can round to a little above 0.
        if row.iter().any(|&v| v != row[0]) {
            scale += 2.0 * sum_squares(row, sum_of(row) / n as f64) / (n - 1) as f64;
        }
    }
    Cloud {
        z,
        norms,
        scale,
        unit,
        back,
    }
}

/// How the solver regularises and stops.
#[derive(Clone, Copy)]
pub struct Rule {
    /// The regularisation, relative to twice the total variance.
    pub epsilon: f64,
    pub max_iter: usize,
    /// Largest error at which an iteration stops.
    pub tol: f64,
}

/// The cost of moving `cloud` onto the points `members` of `sample`, `(e, n)`, the squared distance
/// of the two means, both in the units of the cloud, and the last error.
fn class_cost(sample: &[f64], cloud: &Cloud, members: &[i32], rule: Rule) -> [f64; 3] {
    let (n, q) = (cloud.norms.len(), members.len());
    let e = cloud.z.len() / n;
    // One coordinate per row, as in the cloud.
    let mut points = crate::alloc::with_capacity(e * q);
    let mut apart = 0.0;
    for (coordinate, z) in sample.chunks_exact(n).zip(cloud.z.chunks_exact(n)) {
        let from = points.len();
        let own = members.iter().map(|&i| cloud.unit * coordinate[i as usize]);
        points.extend(own);
        let shift = sum_of(&points[from..]) / q as f64 - sum_of(z) / n as f64;
        apart += shift * shift;
    }
    let mut s = crate::alloc::filled(n * q, 0.0);
    if e > DIRECT {
        multiply(
            TRANS, NO_TRANS, q, n, e, -2.0, &points, q, &cloud.z, n, 0.0, &mut s, n,
        );
    }
    let by = -1.0 / (cloud.scale * rule.epsilon);
    for (k, row) in s.chunks_exact_mut(n).enumerate() {
        let own = points.chunks_exact(q).map(|c| c[k]);
        if e > DIRECT {
            let norm: f64 = own.map(|x| x * x).sum();
            for (s, other) in row.iter_mut().zip(&cloud.norms) {
                *s = by * (*s + norm + other).max(0.0);
            }
        } else {
            for (x, z) in own.zip(cloud.z.chunks_exact(n)) {
                for (s, z) in row.iter_mut().zip(z) {
                    *s += (z - x) * (z - x);
                }
            }
            for s in row {
                *s *= by;
            }
        }
    }
    let (cost, error) = sinkhorn(&Transport { n, q, s }, rule.max_iter, rule.tol);
    [cost * cloud.scale * rule.epsilon, apart, error]
}

/// `z` is `(e, n)`, one coordinate per row. Each is multiplied by its value of `factors`, `(e)`,
/// where 0 leaves it out, and with `standardize` divided by its standard deviation. Replicate `r`
/// is the cloud of the points `rows[r]`, and `members`, `(r, classes, p)`, holds the points of each
/// class, also as columns of `z`; the first `counts`, `(r, classes)`, are valid. `out` is
/// `(3, r, classes)`: cost, squared distance of the means, last error. `scales` receives twice the
/// total variance of each replicate. Below `least` it is 0, and so are the costs. At most `workers`
/// solves are in memory at a time. Returns 0, or 1 when a size does not match or a row is outside
/// of the sample.
#[allow(clippy::too_many_arguments)]
pub fn ot(
    z: &[f64],
    factors: &[f64],
    rows: &[i32],
    members: &[i32],
    counts: &[i32],
    n: usize,
    workers: usize,
    standardize: bool,
    rule: Rule,
    least: f64,
    out: &mut [f64],
    scales: &mut [f64],
) -> i32 {
    let total = counts.len();
    if !(2..=MOST).contains(&n)
        || workers == 0
        || z.is_empty()
        || !z.len().is_multiple_of(n)
        || rows.is_empty()
        || !rows.len().is_multiple_of(n)
        || total == 0
        || !members.len().is_multiple_of(total)
        || total.checked_mul(3) != Some(out.len())
    {
        return 1;
    }
    let (e, r, p) = (z.len() / n, rows.len() / n, members.len() / total);
    if !total.is_multiple_of(r) || scales.len() != r || factors.len() != e {
        return 1;
    }
    // The kernel allocates `(p, n)` and `(e, p)` numbers, and BLAS takes sizes as i32.
    if e > MOST || p > MOST || p.checked_mul(n.max(e)).is_none() {
        return 1;
    }
    let classes = total / r;
    let inside = |i: &i32| (0..n as i32).contains(i);
    if counts.iter().any(|&c| c < 0 || c as usize > p) || !rows.iter().all(inside) {
        return 1;
    }
    let members_of = |k: usize| &members[k * p..k * p + counts[k] as usize];
    if !(0..total).all(|k| members_of(k).iter().all(inside)) {
        return 1;
    }
    let mut sample = crate::alloc::filled(z.len(), 0.0);
    par::for_each_chunk(&mut sample, n, |c, own| {
        centred_coordinate(&z[c * n..(c + 1) * n], factors[c], standardize, own);
    });
    let (costs, others) = out.split_at_mut(total);
    let (aparts, errors) = others.split_at_mut(total);
    for (at, rows) in rows.chunks_exact(n).enumerate() {
        let cloud = cloud_of(&sample, rows);
        // The square of `back` can leave the range of the numbers, so it is applied in two steps.
        let back = |v: f64| v * cloud.back * cloud.back;
        let flat = back(cloud.scale) < least || cloud.scale == 0.0;
        scales[at] = if flat { 0.0 } else { back(cloud.scale) };
        let jobs: Vec<usize> = (at * classes..(at + 1) * classes).collect();
        for jobs in jobs.chunks(workers) {
            let results = par::map(jobs, |&k| {
                if counts[k] == 0 || flat {
                    [0.0; 3]
                } else if cloud.scale.is_finite() {
                    class_cost(&sample, &cloud, members_of(k), rule)
                } else {
                    [f64::NAN; 3]
                }
            });
            for (&k, [cost, apart, error]) in jobs.iter().zip(results) {
                costs[k] = back(cost);
                aparts[k] = back(apart);
                errors[k] = error;
            }
        }
    }
    0
}
