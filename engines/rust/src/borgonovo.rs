//! Borgonovo's delta and the given-data first-order index, by jaxgsa's class-density estimator.

use crate::kde::{Density, Grid};
use crate::par;
use crate::rows::{sum_of, sum_squares};
use crate::series::{Held, Members};
use crate::vector::Vector;

/// Numbers per layout entry: inputs, count rows (1 or inputs), classes and class width.
const LAYOUT: usize = 4;
/// Numbers per column before its values: the state, the lowest value and the range.
const COLUMN: usize = 3;
/// Numbers per resample of a column in the full sample: whether it is constant, the mean, the
/// variance and the bandwidth. The density follows.
const WHOLE: usize = 4;
/// Numbers per resample, column and input: delta, the variance of the class means and whether a
/// class needed the bandwidth floor.
const PART: usize = 3;
/// States of a column. The others are usable and have a 0.
const CONSTANT: f64 = 1.0;
const NON_FINITE: f64 = 2.0;

/// Most rows of resamples that a task holds at a time.
const TOGETHER: usize = 2097152;
/// Most numbers in the full-sample densities of a batch of columns. No size depends on threads.
const ROOM: usize = 4194304;
/// Values per task that loads columns.
const LOAD: usize = 32768;
/// Smallest variance over the mean square that keeps enough digits as a difference.
const SAFE: f64 = 1e-2;
/// Most samples or grid points, because BLAS and the rows count in 32 bits.
const MOST: usize = i32::MAX as usize;

/// Sizes and settings. `factor` and `floor` are NaN for the Silverman rule and the automatic floor.
#[derive(Clone, Copy)]
pub struct Delta<T> {
    pub n: usize,
    pub cols: usize,
    pub reps: usize,
    pub d: usize,
    pub points: usize,
    pub factor: T,
    pub tol: T,
    pub floor: T,
}

/// The classes of one input: where those of the first resample begin among all the members and
/// counts, and the distance to those of the next resample.
struct Input {
    members: usize,
    members_stride: usize,
    counts: usize,
    counts_stride: usize,
    classes: usize,
    width: usize,
}

impl<T: Density> Delta<T> {
    /// Whether the slices have the lengths that the sizes promise.
    fn fits(&self, y: usize, rows: usize, out: usize) -> bool {
        let out_len = self.d.checked_mul(2).and_then(|v| {
            v.checked_add(2)?
                .checked_mul(self.reps)?
                .checked_mul(self.cols)
        });
        (1..=MOST).contains(&self.n)
            && (2..=MOST).contains(&self.points)
            && self.cols > 0
            && self.reps > 0
            && self.d > 0
            && self.n.checked_mul(self.cols) == Some(y)
            && self.reps.checked_mul(self.n) == Some(rows)
            && out_len == Some(out)
    }

    /// The classes of every input, or None when the layout does not fit the sizes or a count does
    /// not fit its class.
    fn inputs(&self, layout: &[u64], members: usize, counts: &[i64]) -> Option<Vec<Input>> {
        let (groups, []) = layout.as_chunks::<LAYOUT>() else {
            return None;
        };
        let mut inputs = Vec::new();
        let (mut members_base, mut counts_base) = (0usize, 0usize);
        for group in groups {
            let [in_group, count_rows, classes, width] = group.map(|v| v as usize);
            if (count_rows != 1 && count_rows != in_group)
                || width > self.n
                || in_group > self.d - inputs.len()
            {
                return None;
            }
            let counts_stride = count_rows.checked_mul(classes)?;
            let counts_end = self
                .reps
                .checked_mul(counts_stride)?
                .checked_add(counts_base)?;
            let own = counts.get(counts_base..counts_end)?;
            if own.iter().any(|&v| v < 0 || v as u64 > width as u64) {
                return None;
            }
            let members_stride = in_group.checked_mul(classes)?.checked_mul(width)?;
            let members_end = self
                .reps
                .checked_mul(members_stride)?
                .checked_add(members_base)?;
            inputs.extend((0..in_group).map(|j| Input {
                members: members_base + j * classes * width,
                members_stride,
                counts: counts_base + if count_rows == 1 { 0 } else { j * classes },
                counts_stride,
                classes,
                width,
            }));
            (members_base, counts_base) = (members_end, counts_end);
        }
        (inputs.len() == self.d && members_base == members && counts_base == counts.len())
            .then_some(inputs)
    }

    fn bandwidth(&self, count: usize, std: T) -> T {
        let factor = if self.factor.is_nan() {
            (T::f(0.75) * T::usz(count)).powf(-0.2)
        } else {
            self.factor
        };
        factor * std
    }

    /// The bandwidth of a class that is nearly constant beside the full sample's bandwidth `whole`.
    fn floor_of(&self, whole: T, step: T) -> T {
        if self.floor.is_nan() {
            (T::f(0.1) * whole).max_num(step)
        } else {
            self.floor * whole
        }
    }

    /// Numbers per resample of a column in the full sample.
    fn whole_len(&self) -> usize {
        WHOLE + self.points
    }
}

/// A column of outputs: its description and its values, moved to a mean of zero.
#[derive(Clone, Copy)]
struct Column<'a, T> {
    about: &'a [T],
    x: &'a [T],
}

impl<'a, T: Density> Column<'a, T> {
    fn new(stored: &'a [T]) -> Self {
        let (about, x) = stored.split_at(COLUMN);
        Column { about, x }
    }

    fn is(&self, state: f64) -> bool {
        self.about[0] == T::f(state)
    }

    /// Whether it has a density.
    fn is_usable(&self) -> bool {
        self.is(0.0)
    }

    /// The output grid.
    fn grid(&self, points: usize) -> Grid<T> {
        Grid {
            low: self.about[1],
            step: self.about[2] / T::usz(points - 1),
            points,
        }
    }
}

/// Stores column `c` of `y`, which has `cols`, in `out`.
fn load_column<T: Density>(y: &[T], cols: usize, c: usize, out: &mut [T]) {
    let (about, x) = out.split_at_mut(COLUMN);
    let (mut low, mut high) = (y[c], y[c]);
    let mut finite = true;
    for (to, row) in x.iter_mut().zip(y.chunks_exact(cols)) {
        let v = row[c];
        *to = v;
        finite &= v.is_finite();
        if v < low {
            low = v;
        }
        if v > high {
            high = v;
        }
    }
    let n = T::usz(x.len());
    let mean = sum_of(x) / n;
    let spread = high - low;
    let state = if !finite || !spread.is_finite() {
        NON_FINITE
    } else if low == high || sum_squares(x, mean) / n == T::ZERO {
        CONSTANT
    } else {
        0.0
    };
    about.copy_from_slice(&[T::f(state), low - mean, spread]);
    for v in x {
        *v = *v - mean;
    }
}

/// The area between two curves, by the trapezoid rule.
fn area_between<T: Density>(a: &[T], b: &[T], step: T) -> T {
    let last = a.len() - 1;
    let ends = (a[0] - b[0]).abs() + (a[last] - b[last]).abs();
    let (va, vb) = (a.chunks_exact(T::LANES), b.chunks_exact(T::LANES));
    let mut total = T::f(-0.5) * ends;
    for (&a, &b) in va.remainder().iter().zip(vb.remainder()) {
        total = total + (a - b).abs();
    }
    let sum = va.zip(vb).fold(T::Lanes::splat(T::ZERO), |sum, (a, b)| {
        sum.add(T::Lanes::load(a).sub(T::Lanes::load(b)).abs())
    });
    (total + sum.sum()) * step
}

/// Buffers of one task: per resample the bandwidth, the mean, the variance and the density.
struct Room<T> {
    h: Vec<T>,
    mean: Vec<T>,
    var: Vec<T>,
    curves: Vec<T>,
    held: Held<T>,
}

impl<T: Density> Room<T> {
    fn new(g: &Delta<T>, reps: usize) -> Self {
        Room {
            h: crate::alloc::filled(reps, T::ZERO),
            mean: crate::alloc::filled(reps, T::ZERO),
            var: crate::alloc::filled(reps, T::ZERO),
            curves: crate::alloc::filled(reps * g.points, T::ZERO),
            held: Held::new(g.n, g.points),
        }
    }

    /// Sets the mean and the mean squared deviation of each resample of `x`. They come from the sums
    /// of column `c` in `powers`, or from the values when rounding could change them. The deviation
    /// is 0 when the values are equal.
    fn moments(&mut self, x: &[T], members: Members, powers: &[T], c: usize) {
        let wide = powers.len() / members.sizes.len();
        for (r, &size) in members.sizes.iter().enumerate() {
            if size == 0 {
                continue;
            }
            let n = T::usz(size);
            let mean = powers[r * wide + 2 * c] / n;
            let square = powers[r * wide + 2 * c + 1] / n;
            let var = square - mean * mean;
            (self.mean[r], self.var[r]) = if self.held.is_shared() && var > T::f(SAFE) * square {
                (mean, var)
            } else {
                let own = members.gather(r, x, &mut self.held.x);
                let mean = sum_of(own) / n;
                let equal = own.iter().all(|&v| v == own[0]);
                let var = if equal {
                    T::ZERO
                } else {
                    sum_squares(own, mean) / n
                };
                (mean, var)
            };
        }
    }

    /// The standard deviation of resample `r` of `count` values, with the `count - 1` rule.
    fn deviation(&self, r: usize, count: usize) -> T {
        (self.var[r] * T::usz(count) / T::usz((count - 1).max(1))).sqrt()
    }

    /// Describes the full resamples of one column in `out`, `whole_len` numbers for each.
    fn whole_sample(
        &mut self,
        g: &Delta<T>,
        column: Column<T>,
        members: Members,
        powers: &[T],
        c: usize,
        out: &mut [T],
    ) {
        if column.is(NON_FINITE) {
            return;
        }
        self.moments(column.x, members, powers, c);
        for (r, out) in out.chunks_exact_mut(g.whole_len()).enumerate() {
            let var = self.var[r];
            self.h[r] = g.bandwidth(g.n, self.deviation(r, g.n));
            let constant = if var > T::ZERO { T::ZERO } else { T::ONE };
            out[..WHOLE].copy_from_slice(&[constant, self.mean[r], var, self.h[r]]);
        }
        if column.is(CONSTANT) {
            return;
        }
        let grid = column.grid(g.points);
        self.held
            .densities(column.x, members, &self.h, grid, &mut self.curves);
        let curves = self.curves.chunks_exact(g.points);
        for (out, curve) in out.chunks_exact_mut(g.whole_len()).zip(curves) {
            out[WHOLE..].copy_from_slice(curve);
        }
    }

    /// Adds what one class adds to delta and to the variance of the class means, `PART` numbers for
    /// each resample. `whole` is the result of `whole_sample`.
    #[allow(clippy::too_many_arguments)]
    fn add_class(
        &mut self,
        g: &Delta<T>,
        column: Column<T>,
        members: Members,
        powers: &[T],
        c: usize,
        whole: &[T],
        out: &mut [T],
    ) {
        if !column.is_usable() {
            return;
        }
        let grid = column.grid(g.points);
        let len = g.whole_len();
        self.moments(column.x, members, powers, c);
        for (r, &count) in members.sizes.iter().enumerate() {
            self.h[r] = T::ZERO;
            if count == 0 {
                continue;
            }
            let h_all = whole[r * len + 3];
            self.h[r] = g.bandwidth(count, self.deviation(r, count));
            if self.h[r] < g.tol * h_all {
                self.h[r] = g.floor_of(h_all, grid.step);
                out[r * PART + 2] = T::ONE;
            }
        }
        self.held
            .densities(column.x, members, &self.h, grid, &mut self.curves);
        for (r, &count) in members.sizes.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let whole = &whole[r * len..(r + 1) * len];
            let curve = &self.curves[r * g.points..(r + 1) * g.points];
            let out = &mut out[r * PART..(r + 1) * PART];
            let share = T::usz(count) / T::usz(g.n);
            let apart = self.mean[r] - whole[1];
            let area = area_between(&whole[WHOLE..], curve, grid.step);
            out[0] = out[0] + T::f(0.5) * share * area;
            out[1] = out[1] + share * apart * apart;
        }
    }
}

/// How a batch of columns is split. A task takes up to `reps` resamples of up to `cols` columns, for
/// the full sample or for one input. The `turns` tasks for the resamples of the same columns follow
/// each other, and a batch has `sets` sets of columns.
struct Plan {
    cols: usize,
    sets: usize,
    reps: usize,
    turns: usize,
}

impl Plan {
    /// Larger tasks share more work, and a job with few columns needs smaller ones to keep all
    /// threads busy.
    fn new<T: Density>(g: &Delta<T>) -> Plan {
        let most = (TOGETHER / g.n).clamp(8, if g.cols < 16 { 48 } else { 128 });
        let turns = g.reps.div_ceil(most);
        let reps = g.reps.div_ceil(turns);
        let per_column = (turns * reps).saturating_mul(g.whole_len());
        let batch = (ROOM / per_column).clamp(1, g.cols);
        let cols = batch.min((g.cols * turns / 4).clamp(1, 8));
        Plan {
            cols,
            sets: batch.div_ceil(cols),
            reps,
            turns,
        }
    }

    /// Columns per batch.
    fn batch(&self) -> usize {
        self.sets * self.cols
    }

    /// Places for a resample of a column in the result of a task.
    fn task(&self) -> usize {
        self.cols * self.reps
    }

    /// Places in the results of a batch.
    fn places(&self) -> usize {
        self.sets * self.turns * self.task()
    }

    /// The place of resample `r` of column `c` of the batch.
    fn place(&self, c: usize, r: usize) -> usize {
        (c / self.cols * self.turns + r / self.reps) * self.task()
            + c % self.cols * self.reps
            + r % self.reps
    }

    /// The first column of the batch and the first resample of task `t`.
    fn start(&self, t: usize) -> (usize, usize) {
        (t / self.turns * self.cols, t % self.turns * self.reps)
    }
}

/// One analysis: the stored columns and the inputs of [`borgonovo`].
struct Job<'a, T> {
    g: Delta<T>,
    plan: Plan,
    columns: Vec<T>,
    rows: &'a [i32],
    inputs: Vec<Input>,
    members: &'a [i32],
    counts: &'a [i64],
}

impl<T: Density> Job<'_, T> {
    fn column(&self, c: usize) -> Column<'_, T> {
        let span = COLUMN + self.g.n;
        Column::new(&self.columns[c * span..(c + 1) * span])
    }

    /// The columns of a task from column `from` on.
    fn columns_from(&self, from: usize) -> Vec<Column<'_, T>> {
        let end = (from + self.plan.cols).min(self.g.cols);
        (from..end).map(|c| self.column(c)).collect()
    }

    /// Writes the full-sample results of task `t` of the batch from column `base` on.
    fn whole_task(&self, base: usize, t: usize, out: &mut [T]) {
        let (g, plan) = (&self.g, &self.plan);
        let (set, low) = plan.start(t);
        let columns = self.columns_from(base + set);
        if columns.is_empty() {
            return;
        }
        out.fill(T::ZERO);
        let now = plan.reps.min(g.reps - low);
        let members = Members {
            rows: self.rows,
            stride: g.n,
            first: low * g.n,
            sizes: &crate::alloc::filled(now, g.n),
        };
        let mut room = Room::new(g, now);
        room.held.hold(members);
        let powers = room.held.power_sums(&values(&columns), now);
        let by_column = out.chunks_exact_mut(plan.reps * g.whole_len());
        for (c, (&column, out)) in columns.iter().zip(by_column).enumerate() {
            let out = &mut out[..now * g.whole_len()];
            room.whole_sample(g, column, members, &powers, c, out);
        }
    }

    /// Writes the class results of task `t` of the batch from column `base` on. `whole` has the
    /// full-sample results of the batch.
    fn part_task(&self, base: usize, t: usize, whole: &[T], out: &mut [T]) {
        let (g, plan) = (&self.g, &self.plan);
        let per_input = plan.turns * plan.sets;
        let input = &self.inputs[t / per_input];
        let (set, low) = plan.start(t % per_input);
        let columns = self.columns_from(base + set);
        if columns.is_empty() {
            return;
        }
        out.fill(T::ZERO);
        let now = plan.reps.min(g.reps - low);
        let mut room = Room::new(g, now);
        let x = values(&columns);
        let mut sizes = crate::alloc::filled(now, 0);
        for k in 0..input.classes {
            for (r, size) in sizes.iter_mut().enumerate() {
                *size = self.counts[input.counts + (low + r) * input.counts_stride + k] as usize;
            }
            if sizes.iter().all(|&size| size == 0) {
                continue;
            }
            let members = Members {
                rows: self.members,
                stride: input.members_stride,
                first: input.members + low * input.members_stride + k * input.width,
                sizes: &sizes,
            };
            room.held.hold(members);
            let powers = room.held.power_sums(&x, now);
            let by_column = out.chunks_exact_mut(plan.reps * PART);
            for (c, (&column, out)) in columns.iter().zip(by_column).enumerate() {
                let at = plan.place(set + c, low);
                let whole = &whole[at * g.whole_len()..(at + now) * g.whole_len()];
                room.add_class(
                    g,
                    column,
                    members,
                    &powers,
                    c,
                    whole,
                    &mut out[..now * PART],
                );
            }
        }
    }

    /// Writes the results of column `c`, whose batch begins at `base`, to `out`, which starts at 0.
    fn write_column(&self, base: usize, c: usize, whole: &[T], parts: &[T], out: &mut [T]) {
        let (g, d) = (&self.g, self.g.d);
        let column = self.column(c);
        let len = 2 * d + 2;
        for (r, out) in out.chunks_exact_mut(g.cols * len).enumerate() {
            let out = &mut out[c * len..(c + 1) * len];
            if column.is(NON_FINITE) {
                out[..2 * d].fill(T::NAN);
                continue;
            }
            let place = self.plan.place(c - base, r);
            let about = &whole[place * g.whole_len()..][..WHOLE];
            if about[0] == T::ONE {
                out[2 * d] = T::ONE;
                continue;
            }
            if column.is(CONSTANT) {
                continue;
            }
            for j in 0..d {
                let part = &parts[(j * self.plan.places() + place) * PART..][..PART];
                out[j] = part[0];
                out[d + j] = part[1] / about[2];
                if part[2] == T::ONE {
                    out[2 * d + 1] = T::ONE;
                }
            }
        }
    }
}

/// The values of some columns.
fn values<'a, T>(columns: &[Column<'a, T>]) -> Vec<&'a [T]> {
    columns.iter().map(|column| column.x).collect()
}

/// Delta and S1 of every replicate and column. `y` is `(n, cols)` and `rows` `(reps, n)`. The groups
/// follow each other in `members`, `(reps, inputs, classes, width)` each, and in `counts`,
/// `(reps, count rows, classes)` each, with four numbers per group in `layout`. `out` is
/// `(reps, cols, 2 d + 2)`: delta, S1, whether the resample is constant and whether a class needed
/// the bandwidth floor. A column with a non-finite value is NaN. Returns 0, or 1 when a size does
/// not match.
pub fn borgonovo<T: Density>(
    y: &[T],
    g: Delta<T>,
    rows: &[i32],
    layout: &[u64],
    members: &[i32],
    counts: &[i64],
    out: &mut [T],
) -> i32 {
    if !g.fits(y.len(), rows.len(), out.len()) {
        return 1;
    }
    let Some(inputs) = g.inputs(layout, members.len(), counts) else {
        return 1;
    };
    let plan = Plan::new(&g);
    let (Some(whole_len), Some(parts_len)) = (
        plan.places().checked_mul(g.whole_len()),
        plan.places().checked_mul(g.d * PART),
    ) else {
        return 1;
    };
    out.fill(T::ZERO);
    let span = COLUMN + g.n;
    let mut columns = crate::alloc::filled(g.cols * span, T::ZERO);
    let few = (LOAD / g.n).max(1);
    par::for_each_chunk(&mut columns, few * span, |t, part| {
        for (i, column) in part.chunks_exact_mut(span).enumerate() {
            load_column(y, g.cols, t * few + i, column);
        }
    });
    let mut whole = crate::alloc::filled(whole_len, T::ZERO);
    let mut parts = crate::alloc::filled(parts_len, T::ZERO);
    let job = Job {
        g,
        plan,
        columns,
        rows,
        inputs,
        members,
        counts,
    };
    let task = job.plan.task();
    for base in (0..g.cols).step_by(job.plan.batch()) {
        par::for_each_chunk(&mut whole, task * g.whole_len(), |t, part| {
            job.whole_task(base, t, part);
        });
        par::for_each_chunk(&mut parts, task * PART, |t, part| {
            job.part_task(base, t, &whole, part);
        });
        for c in base..(base + job.plan.batch()).min(g.cols) {
            job.write_column(base, c, &whole, &parts, out);
        }
    }
    0
}
