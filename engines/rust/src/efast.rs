//! The eFAST kernel: the share of the power of each search curve at the frequencies of its own
//! input, and at the low frequencies of the others.
//!
//! It needs few frequencies, and Parseval's theorem gives the variance, so there is no full Fourier
//! transform. The points split into `split` interleaved parts. One sum over the parts and then one
//! along a part give each frequency, for a curve of any length.

use crate::par;
use crate::vector::Vector;

/// Search curves side by side.
const CURVES: usize = 8;
/// Outputs per task.
const SWEEP: usize = 32768;

/// One number for each of the curves side by side.
type Lanes = [f64; CURVES];
const ZERO: Lanes = [0.0; CURVES];

/// `to += x * by`.
#[inline(always)]
fn add_scaled(to: &mut Lanes, x: &Lanes, by: f64) {
    for l in 0..CURVES {
        to[l] = x[l].mul_add(by, to[l]);
    }
}

/// What to read from curves of `n` points.
struct Spectrum {
    n: usize,
    split: usize,
    /// How many of the frequencies `wanted`, from the first on, are the low ones.
    low: usize,
    wanted: Vec<usize>,
    /// The sine and the cosine of one turn in `n` steps.
    turn: Vec<(f64, f64)>,
}

impl Spectrum {
    fn new(n: usize, omega: usize, harmonics: usize, low: usize) -> Self {
        let mut wanted: Vec<usize> = crate::alloc::with_capacity(low + harmonics);
        wanted.extend((1..=low).chain((1..=harmonics).map(|p| p * omega)));
        // The two sums take about this many steps per point, the least near the root of the count.
        let steps = |split: usize| split / 2 + wanted.len() / split;
        let mut split = 1;
        for p in 2..=n.min(wanted.len()) {
            if n.is_multiple_of(p) && steps(p) < steps(split) {
                split = p;
            }
        }
        let turn = crate::alloc::collected(
            (0..n).map(|r| (2.0 * std::f64::consts::PI * r as f64 / n as f64).sin_cos()),
        );
        Self {
            n,
            split,
            low,
            wanted,
            turn,
        }
    }

    /// The sine and the cosine of the angles `0`, `step`, `2 step`, ..., for a `step` below `n`.
    #[inline(always)]
    fn turns(&self, step: usize) -> impl Iterator<Item = (f64, f64)> + '_ {
        let mut at = 0;
        std::iter::repeat_with(move || {
            let now = self.turn[at];
            at += step;
            if at >= self.n {
                at -= self.n;
            }
            now
        })
    }

    /// For each curve, the real and the imaginary part of `sum x[i] exp(-2 pi j i step / n)`.
    fn real_sum(&self, x: &[Lanes], step: usize) -> (Lanes, Lanes) {
        let (mut re, mut im) = (ZERO, ZERO);
        for (x, (sine, cosine)) in x.iter().zip(self.turns(step)) {
            add_scaled(&mut re, x, cosine);
            add_scaled(&mut im, x, -sine);
        }
        (re, im)
    }

    /// For each curve, the power of `sum (re[i] + j im[i]) exp(-2 pi j i step / n)`.
    // When this is inlined, the compiler turns a part of the loop into scalar instructions.
    #[inline(never)]
    fn power_of_sum(&self, re: &[Lanes], im: &[Lanes], step: usize) -> Lanes {
        let (mut a, mut b, mut c, mut d) = (ZERO, ZERO, ZERO, ZERO);
        for ((x, u), (sine, cosine)) in re.iter().zip(im).zip(self.turns(step)) {
            add_scaled(&mut a, x, cosine);
            add_scaled(&mut b, u, sine);
            add_scaled(&mut c, u, cosine);
            add_scaled(&mut d, x, sine);
        }
        let (re, im) = (a.add(b), c.sub(d));
        re.mul(re).add(im.mul(im))
    }

    /// The power of each curve of `w.y` at the low frequencies, and at the others.
    fn band_power(&self, w: &mut Room) -> (Lanes, Lanes) {
        let gap = self.n / self.split;
        for q in 0..gap {
            for (to, from) in w.column.iter_mut().zip(w.y[q..].iter().step_by(gap)) {
                *to = *from;
            }
            for j in 0..=self.split / 2 {
                let at = j * gap + q;
                (w.re[at], w.im[at]) = self.real_sum(&w.column, j * gap);
            }
        }
        let (mut low, mut own) = (ZERO, ZERO);
        for (i, &k) in self.wanted.iter().enumerate() {
            let j = k % self.split;
            // The sums `split - j` are the conjugates of the sums `j`, and the other way round
            // gives the same power.
            let (row, step) = if 2 * j <= self.split {
                (j, k)
            } else {
                (self.split - j, self.n - k)
            };
            let part = row * gap..(row + 1) * gap;
            let power = self.power_of_sum(&w.re[part.clone()], &w.im[part], step);
            let band = if i < self.low { &mut low } else { &mut own };
            for l in 0..CURVES {
                band[l] += power[l];
            }
        }
        (low, own)
    }
}

/// Buffers for the curves side by side.
struct Room {
    y: Vec<Lanes>,
    column: Vec<Lanes>,
    re: Vec<Lanes>,
    im: Vec<Lanes>,
}

impl Room {
    fn new(t: &Spectrum) -> Self {
        let sums = (t.split / 2 + 1) * (t.n / t.split);
        Self {
            y: crate::alloc::filled(t.n, ZERO),
            column: crate::alloc::filled(t.split, ZERO),
            re: crate::alloc::filled(sums, ZERO),
            im: crate::alloc::filled(sums, ZERO),
        }
    }
}

/// Changes curve `l` of `y` to its distance from the mean, over its spread. Returns its variance in
/// that unit: 0 for a spread below `least`, and NaN when a value is not finite.
fn centre_curve(y: &mut [Lanes], l: usize, least: f64) -> f64 {
    let n = y.len() as f64;
    let (mut low, mut high, mut finite) = (f64::INFINITY, f64::NEG_INFINITY, true);
    for row in y.iter() {
        let v = row[l];
        low = if v < low { v } else { low };
        high = if v > high { v } else { high };
        finite &= v.is_finite();
    }
    if !finite {
        return f64::NAN;
    }
    // The spread of finite values can overflow. Half of it does not.
    let half = if high - low < f64::INFINITY { 1.0 } else { 0.5 };
    let spread = high * half - low * half;
    if spread < least {
        return 0.0;
    }
    let mut mean = 0.0;
    for row in y.iter_mut() {
        row[l] = (row[l] * half - low * half) / spread;
        mean += row[l] / n;
    }
    let mut variance = 0.0;
    for row in y.iter_mut() {
        row[l] -= mean;
        variance += row[l] * row[l] / n;
    }
    variance
}

/// `y`, `(d n, s)`, holds one search curve of `n` rows per input. The input of a curve moves at the
/// frequency `omega`, and the others at `low` or less. `out`, `(d, s, 3)`, receives S1, the share of
/// the variance at `omega` and its first `harmonics` multiples, then ST, the share above `low`, then
/// 1 for a curve without variance and 0 otherwise. A curve whose spread is below `least` has none.
/// Its indices, and those of a curve with a non-finite value, are NaN. Returns 0, or 1 when a size
/// does not match.
#[allow(clippy::too_many_arguments)]
pub fn efast(
    y: &[f64],
    n: usize,
    d: usize,
    omega: usize,
    harmonics: usize,
    low: usize,
    least: f64,
    out: &mut [f64],
) -> i32 {
    let (Some(rows), Some(top)) = (n.checked_mul(d), omega.checked_mul(harmonics)) else {
        return 1;
    };
    if rows == 0 || y.is_empty() || !y.len().is_multiple_of(rows) {
        return 1;
    }
    if omega == 0 || top >= n || low >= n {
        return 1;
    }
    let s = y.len() / rows;
    if (d * s).checked_mul(3) != Some(out.len()) {
        return 1;
    }
    let t = Spectrum::new(n, omega, harmonics, low);
    let per = (SWEEP / n / CURVES).max(1) * CURVES;
    let sweep = |task: usize, part: &mut [f64]| {
        let mut w = Room::new(&t);
        for (block, to) in part.chunks_mut(3 * CURVES).enumerate() {
            let to = to.as_chunks_mut::<3>().0;
            let first = task * per + block * CURVES;
            let start: [usize; CURVES] = std::array::from_fn(|l| {
                let c = first + l;
                c / s * n * s + c % s
            });
            let start = &start[..to.len()];
            for (i, row) in w.y.iter_mut().enumerate() {
                for (v, at) in row.iter_mut().zip(start) {
                    *v = y[at + i * s];
                }
            }
            let mut variance = ZERO;
            for (l, v) in variance.iter_mut().enumerate().take(to.len()) {
                *v = centre_curve(&mut w.y, l, least);
            }
            let (below, own) = t.band_power(&mut w);
            for (l, to) in to.iter_mut().enumerate() {
                let flat = variance[l] == 0.0;
                let share = if flat {
                    f64::NAN
                } else {
                    2.0 / (n as f64 * n as f64 * variance[l])
                };
                *to = [
                    own[l] * share,
                    1.0 - below[l] * share,
                    f64::from(u8::from(flat)),
                ];
            }
        }
    };
    if out.len() <= 3 * per {
        // One task: the calling thread does it without a wake-up of the pool.
        sweep(0, out);
    } else {
        par::for_each_chunk(out, 3 * per, sweep);
    }
    0
}
