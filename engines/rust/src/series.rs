//! Gaussian density estimates of many resamples of one sample, as Fourier series.
//!
//! On an interval of length `L` that holds the samples, the grid and a margin, the density with
//! bandwidth `h` is `f(g) = 1/L sum_k c_k exp(-(h w k)^2 / 2) (cos(w k g) C_k + sin(w k g) S_k)`,
//! with `w = 2 pi / L`, `c_0 = 1`, `c_k = 2`, and `C_k` and `S_k` the means of `cos(w k x)` and
//! `sin(w k x)` over the resample (Silverman 1982, algorithm AS 176, doi:10.2307/2347084). The sines
//! and cosines do not depend on the bandwidth, so all resamples share one table of them.

use crate::blas::{multiply, NO_TRANS, TRANS};
use crate::kde::{density, Density, Grid, Scratch};
use crate::vector::Vector;

/// Most terms of a series. A narrower density comes from `density`.
const TERMS: usize = 256;
/// Samples in one table of waves.
const NEAREST: usize = 512;
/// Up to this many resamples are too few to pay for shared tables, so each is computed on its own.
const ALONE: usize = 2;

/// Rough costs in ns, to choose between the series and `density`: a sample in the table and each of
/// its terms, one multiplication of a matrix product, and a sample at a grid point in `density`.
const COST_SAMPLE: f64 = 25.0;
const COST_WAVE: f64 = 0.7;
const COST_PRODUCT: f64 = 0.02;
const COST_DIRECT: f64 = 0.18;

/// The rows of some resamples: `sizes[r]` numbers from `rows[r * stride + first]` on.
#[derive(Clone, Copy)]
pub struct Members<'a> {
    pub rows: &'a [i32],
    pub stride: usize,
    pub first: usize,
    pub sizes: &'a [usize],
}

impl<'a> Members<'a> {
    pub fn of(&self, r: usize) -> &'a [i32] {
        &self.rows[r * self.stride + self.first..][..self.sizes[r]]
    }

    /// Writes the values of `y` in the rows of resample `r` to `room`, and returns them.
    pub fn gather<'b, T: Density>(&self, r: usize, y: &[T], room: &'b mut [T]) -> &'b [T] {
        let own = &mut room[..self.sizes[r]];
        for (to, &i) in own.iter_mut().zip(self.of(r)) {
            *to = y[i as usize];
        }
        own
    }
}

/// The samples of some resamples, and work space that the classes of one task reuse, because new
/// memory is slow.
pub struct Held<T> {
    /// The different samples, or none for up to `ALONE` resamples.
    at: Vec<usize>,
    /// How often each resample holds each of the samples `at`, one row per resample.
    weight: Vec<T>,
    /// For `hold`: a 0 for each sample.
    seen: Vec<u32>,
    /// Room for one value per sample.
    pub x: Vec<T>,
    powers: Vec<T>,
    table: Vec<T>,
    sum: Vec<T>,
    panel: Vec<T>,
    factor: Vec<T>,
    direct: Scratch<T>,
}

/// Makes `v` at least `len` long, and returns that part. Its old numbers may be lost.
pub fn make_room<T: Density>(v: &mut Vec<T>, len: usize) -> &mut [T] {
    if v.len() < len {
        *v = crate::alloc::filled(len, T::ZERO);
    }
    &mut v[..len]
}

impl<T: Density> Held<T> {
    pub fn new(n: usize, points: usize) -> Self {
        Held {
            at: crate::alloc::with_capacity(n),
            weight: Vec::new(),
            seen: crate::alloc::filled(n, 0),
            x: crate::alloc::filled(n, T::ZERO),
            powers: Vec::new(),
            table: Vec::new(),
            sum: Vec::new(),
            panel: Vec::new(),
            factor: crate::alloc::filled(TERMS, T::ZERO),
            direct: Scratch::new(n, points),
        }
    }

    /// Whether the resamples share tables.
    pub fn is_shared(&self) -> bool {
        !self.at.is_empty()
    }

    /// Collects the rows of each resample.
    pub fn hold(&mut self, members: Members) {
        self.at.clear();
        let reps = members.sizes.len();
        if reps <= ALONE {
            return;
        }
        // `seen` holds the place of a sample in `at`, plus 1.
        if members.sizes.contains(&self.seen.len()) {
            // A full resample holds nearly every sample.
            self.at.extend(0..self.seen.len());
            for (i, seen) in self.seen.iter_mut().enumerate() {
                *seen = i as u32 + 1;
            }
        } else {
            for r in 0..reps {
                for &i in members.of(r) {
                    let seen = &mut self.seen[i as usize];
                    if *seen == 0 {
                        self.at.push(i as usize);
                        *seen = self.at.len() as u32;
                    }
                }
            }
        }
        let p = self.at.len();
        let weight = make_room(&mut self.weight, reps * p);
        weight.fill(T::ZERO);
        for r in 0..reps {
            let own = &mut weight[r * p..(r + 1) * p];
            for &i in members.of(r) {
                let count = &mut own[self.seen[i as usize] as usize - 1];
                *count = *count + T::ONE;
            }
        }
        for &i in &self.at {
            self.seen[i] = 0;
        }
    }

    /// The sums of the values and of their squares in each of the `reps` resamples, for each of
    /// `columns`: two numbers per column for each resample. They are 0 when nothing is shared.
    pub fn power_sums(&mut self, columns: &[&[T]], reps: usize) -> Vec<T> {
        let wide = 2 * columns.len();
        let mut out = crate::alloc::filled(wide * reps, T::ZERO);
        let p = self.at.len();
        if p == 0 {
            return out;
        }
        let powers = make_room(&mut self.powers, wide * p);
        for (row, &i) in powers.chunks_exact_mut(wide).zip(&self.at) {
            for (to, x) in row.as_chunks_mut::<2>().0.iter_mut().zip(columns) {
                *to = [x[i], x[i] * x[i]];
            }
        }
        multiply(
            NO_TRANS,
            NO_TRANS,
            reps,
            wide,
            p,
            T::ONE,
            &self.weight,
            p,
            powers,
            wide,
            T::ZERO,
            &mut out,
            wide,
        );
        out
    }

    /// The densities of the resamples of `y`, one row of `out` for each, with the bandwidths `h`.
    /// The series needs fewer steps for many resamples, and `density` for few or for a narrow
    /// bandwidth. The rows of `out` for a bandwidth of 0 are 0. `members` are those of `hold`.
    pub fn densities(&mut self, y: &[T], members: Members, h: &[T], grid: Grid<T>, out: &mut [T]) {
        let wave = self.best_wave(y, members.sizes, h, grid);
        if let Some(g) = wave {
            self.series_densities(members.sizes, h, grid, g, out);
        }
        for (r, out) in out.chunks_exact_mut(grid.points).enumerate() {
            if wave.is_some_and(|g| h[r] > T::ZERO && g.needs(h[r]) <= g.terms) {
                continue;
            }
            let own = members.gather(r, y, &mut self.x);
            density(own, h[r], grid, &mut self.direct, out);
        }
    }

    /// The series for the resamples, or None when `density` is faster. Leaves the values of the
    /// samples in `x`.
    fn best_wave(&mut self, y: &[T], sizes: &[usize], h: &[T], grid: Grid<T>) -> Option<Wave<T>> {
        let p = self.at.len();
        if p == 0 {
            return None;
        }
        let (mut low, mut high) = (T::INF, T::NEG_INF);
        for (to, &i) in self.x.iter_mut().zip(&self.at) {
            let v = y[i];
            *to = v;
            if v < low {
                low = v;
            }
            if v > high {
                high = v;
            }
        }
        let widest = h.iter().fold(T::ZERO, |most, &v| most.max_num(v));
        let mut g = Wave::new(low, high, widest, grid);
        let terms = h.iter().filter(|&&h| h > T::ZERO).map(|&h| g.needs(h));
        g.terms = terms.filter(|&terms| terms <= TERMS).max()?;
        let members: usize = sizes.iter().sum();
        let terms = g.terms as f64;
        let row = COST_SAMPLE + terms * COST_WAVE + 2.0 * terms * h.len() as f64 * COST_PRODUCT;
        let series = (p + g.points()) as f64 * row;
        (series < members as f64 * grid.points as f64 * COST_DIRECT).then_some(g)
    }

    /// The densities of the samples in `x`. The rows of a resample that needs more terms than `g`
    /// has are 0.
    fn series_densities(
        &mut self,
        sizes: &[usize],
        h: &[T],
        grid: Grid<T>,
        g: Wave<T>,
        out: &mut [T],
    ) {
        let len = 2 * g.terms;
        let (reps, p) = (sizes.len(), self.at.len());
        let sum = make_room(&mut self.sum, reps * len);
        let table = make_room(&mut self.table, p.min(NEAREST) * len);
        for (t, x) in self.x[..p].chunks(NEAREST).enumerate() {
            for (row, &v) in table.chunks_exact_mut(len).zip(x) {
                waves(g.w * (v - g.middle), row);
            }
            multiply(
                NO_TRANS,
                NO_TRANS,
                reps,
                len,
                x.len(),
                T::ONE,
                &self.weight[t * NEAREST..],
                p,
                table,
                len,
                if t == 0 { T::ZERO } else { T::ONE },
                sum,
                len,
            );
        }
        for (r, sum) in sum.chunks_exact_mut(len).enumerate() {
            let terms = if h[r] > T::ZERO { g.needs(h[r]) } else { 0 };
            let own = if terms > g.terms { 0 } else { terms };
            let scale = g.w / (T::f(std::f64::consts::PI) * T::usz(sizes[r].max(1)));
            damp(h[r] * g.w, scale, &mut self.factor[..own], sum);
        }
        let panel = make_room(&mut self.panel, g.points() * len);
        for (j, row) in panel.chunks_exact_mut(len).enumerate() {
            let point = grid.low + grid.step * T::usz(g.first + j);
            waves(g.w * (point - g.middle), row);
        }
        out.fill(T::ZERO);
        multiply(
            NO_TRANS,
            TRANS,
            reps,
            g.points(),
            len,
            T::ONE,
            sum,
            len,
            panel,
            len,
            T::ZERO,
            &mut out[g.first..],
            grid.points,
        );
    }
}

/// Fills `row` with the cosines and sines of `k angle`, in turns of one vector each.
#[inline]
fn waves<T: Density>(angle: T, row: &mut [T]) {
    let (s, c) = angle.sin_cos();
    let (mut re, mut im) = (T::ONE, T::ZERO);
    let (start, rest) = row.split_at_mut(2 * T::LANES);
    let (cosines, sines) = start.split_at_mut(T::LANES);
    for (cosine, sine) in cosines.iter_mut().zip(sines.iter_mut()) {
        *cosine = re;
        *sine = im;
        (re, im) = (re * c - im * s, re * s + im * c);
    }
    let (vc, vs) = (T::Lanes::splat(re), T::Lanes::splat(im));
    let (mut a, mut b) = (T::Lanes::load(cosines), T::Lanes::load(sines));
    for to in rest.chunks_exact_mut(2 * T::LANES) {
        (a, b) = (a.mul(vc).sub(b.mul(vs)), a.mul(vs).add(b.mul(vc)));
        let (cosines, sines) = to.split_at_mut(T::LANES);
        a.store(cosines);
        b.store(sines);
    }
}

/// The interval of a series: the frequency `w`, the number of terms, and the grid points from
/// `first` to `last` around `middle`. The density is 0 at the others.
#[derive(Clone, Copy)]
struct Wave<T> {
    w: T,
    terms: usize,
    middle: T,
    first: usize,
    last: usize,
}

impl<T: Density> Wave<T> {
    /// The interval for samples from `low` to `high`, with bandwidths up to `widest`, and no terms
    /// yet. The copies of the samples one period away then do not reach the grid points.
    fn new(low: T, high: T, widest: T, grid: Grid<T>) -> Self {
        let far = T::REACH * widest;
        let place = |v: T| ((v - grid.low) / grid.step).to_f64();
        // The casts turn a negative place and NaN into 0.
        let first = (place(low - far).floor() as usize).min(grid.points - 1);
        let last = (place(high + far).ceil() as usize).clamp(first, grid.points - 1);
        let a = grid.low + T::usz(first) * grid.step;
        let b = grid.low + T::usz(last) * grid.step;
        let period = high.max_num(b) - low.min_num(a) + far;
        Wave {
            w: T::f(std::f64::consts::TAU) / period,
            terms: 0,
            middle: T::f(0.5) * (a + b),
            first,
            last,
        }
    }

    /// Grid points in the interval.
    fn points(&self) -> usize {
        self.last - self.first + 1
    }

    /// How many terms the bandwidth `h` needs, in whole vectors, or more than `TERMS`.
    fn needs(&self, h: T) -> usize {
        let last = (T::REACH / (h * self.w)).to_f64();
        if last < TERMS as f64 {
            (last as usize + 1).next_multiple_of(2 * T::LANES)
        } else {
            TERMS + 1
        }
    }
}

/// Turns sums of waves into the coefficients of the density: `sum *= scale exp(-(spread k)^2 / 2)`,
/// and 0 for the terms after those of `factor`, which is work space.
fn damp<T: Density>(spread: T, scale: T, factor: &mut [T], sum: &mut [T]) {
    for (k, to) in factor.iter_mut().enumerate() {
        let at = spread * T::usz(k);
        // The terms are rounded up to full vectors, and `exp_normal` is wrong for a tiny result.
        *to = if at <= T::REACH {
            (T::f(-0.5) * at * at).exp_normal() * scale
        } else {
            T::ZERO
        };
    }
    if let Some(first) = factor.first_mut() {
        *first = *first * T::f(0.5);
    }
    let (own, rest) = sum.split_at_mut(2 * factor.len());
    let pairs = own.chunks_exact_mut(2 * T::LANES);
    for (pair, factor) in pairs.zip(factor.chunks_exact(T::LANES)) {
        let factor = T::Lanes::load(factor);
        for to in pair.chunks_exact_mut(T::LANES) {
            T::Lanes::load(to).mul(factor).store(to);
        }
    }
    rest.fill(T::ZERO);
}
