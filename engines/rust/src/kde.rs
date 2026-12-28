//! Gaussian density estimates on an evenly spaced grid.
//!
//! With a sample at distance `z` from the middle of a stretch of grid and a grid point at `u`, both
//! in bandwidths, `exp(-(u - z)^2 / 2) = exp(-z^2 / 2) * exp(u z) * exp(-u^2 / 2)`. The middle
//! factor is a power that grows by one multiplication per grid point, and the last does not depend
//! on the sample. So a sample costs two `exp` and then one multiplication per grid point. Every term
//! is positive, so no digits cancel.

use crate::real::Real;
use crate::vector::Vector;

const SQRT_2PI: f64 = 2.5066282746310002;
/// Exponents below `-EXP_LIMIT` count as it, so that `exp_normal` stays normal.
pub const EXP_LIMIT: f64 = 700.0;
/// 1 / k! from k = 12 down to 0.
const TERMS: [f64; 13] = [
    2.08767569878681e-9,
    2.505210838544172e-8,
    2.755731922398589e-7,
    2.7557319223985893e-6,
    2.48015873015873e-5,
    1.984126984126984e-4,
    1.388888888888889e-3,
    8.333333333333333e-3,
    4.1666666666666664e-2,
    1.6666666666666666e-1,
    0.5,
    1.0,
    1.0,
];
/// Adding this leaves the nearest whole number in the low bits.
const ROUND: f64 = 6755399441055744.0;
const LN2_HIGH: f64 = 0.6931471803691238;
const LN2_LOW: f64 = 1.9082149292705877e-10;
const EXP_BIAS: u64 = 1023;
const EXP_SHIFT: u32 = 52;
/// Vectors of samples that `add_powers` takes at a time.
const TOGETHER: usize = 4;

/// What the density estimates need of a precision.
pub trait Density: Real {
    type Lanes: Vector<Self>;
    /// The length of `Lanes`.
    const LANES: usize;
    /// A sample further than this many bandwidths from a grid point adds nothing at working
    /// precision.
    const REACH: Self;
    /// Longest half-stretch of grid, in bandwidths, that keeps every factor in the number range.
    const HALF: Self;

    /// `exp(x)` for an `x` whose result is a normal number. It has no branches, so loops vectorize.
    fn exp_normal(self) -> Self;
}

macro_rules! impl_density {
    (
        $t:ty, lanes: $lanes:expr, reach: $reach:expr, half: $half:expr, round: $round:expr,
        ln2: $ln2_high:expr, $ln2_low:expr, bias: $bias:expr, shift: $shift:expr
    ) => {
        impl Density for $t {
            type Lanes = [$t; $lanes];
            const LANES: usize = $lanes;
            const REACH: Self = $reach;
            const HALF: Self = $half;

            #[inline(always)]
            fn exp_normal(self) -> Self {
                // Adding `round` leaves the nearest whole number in the low bits.
                let t = Real::mul_add(self, std::f64::consts::LOG2_E as $t, $round);
                let k = t - $round;
                let r = Real::mul_add(-k, $ln2_low, Real::mul_add(-k, $ln2_high, self));
                let mut p = TERMS[0] as $t;
                for &term in &TERMS[1..] {
                    p = Real::mul_add(p, r, term as $t);
                }
                p * <$t>::from_bits(t.to_bits().wrapping_add($bias) << $shift)
            }
        }
    };
}

impl_density!(
    f64, lanes: 4, reach: 8.5, half: 20.0, round: ROUND,
    ln2: LN2_HIGH, LN2_LOW, bias: EXP_BIAS, shift: EXP_SHIFT
);
// exp(-6^2 / 2) is 2e-8, and exponents must stay below 87.
impl_density!(
    f32, lanes: 8, reach: 6.0, half: 5.0, round: 12582912.0,
    ln2: 355.0 / 512.0, -2.121_944_4e-4, bias: 127, shift: 23
);

/// `exp(x) - 1` with a small relative error also near 0, for the same `x` as `exp_normal`.
#[inline(always)]
pub fn expm1_normal(x: f64) -> f64 {
    let t = x * std::f64::consts::LOG2_E + ROUND;
    let k = t - ROUND;
    let r = x - k * LN2_HIGH - k * LN2_LOW;
    let mut p = TERMS[0];
    for &term in &TERMS[1..12] {
        p = p * r + term;
    }
    let s = f64::from_bits(t.to_bits().wrapping_add(EXP_BIAS) << EXP_SHIFT);
    s * (p * r) + (s - 1.0)
}

/// `points` evenly spaced values from `low`.
#[derive(Clone, Copy)]
pub struct Grid<T> {
    pub low: T,
    pub step: T,
    pub points: usize,
}

/// Work space for `density`: one entry per sample in `z`, `power` and `ratio`, with room for whole
/// groups of vectors, then one vector per grid point in `lanes` and one number in `table`.
pub struct Scratch<T> {
    z: Vec<T>,
    power: Vec<T>,
    ratio: Vec<T>,
    lanes: Vec<T>,
    table: Vec<T>,
}

impl<T: Density> Scratch<T> {
    pub fn new(samples: usize, points: usize) -> Self {
        let n = samples.next_multiple_of(TOGETHER * T::LANES);
        Scratch {
            z: crate::alloc::filled(n, T::ZERO),
            power: crate::alloc::filled(n, T::ZERO),
            ratio: crate::alloc::filled(n, T::ZERO),
            lanes: crate::alloc::filled(points * T::LANES, T::ZERO),
            table: crate::alloc::filled(points, T::ZERO),
        }
    }
}

/// Vector `k` of `lanes` grows by `power * ratio^k`, summed over groups of samples.
fn add_powers<T: Density>(power: &[T], ratio: &[T], lanes: &mut [T]) {
    let group = TOGETHER * T::LANES;
    for (power, ratio) in power.chunks_exact(group).zip(ratio.chunks_exact(group)) {
        let mut p: [T::Lanes; TOGETHER] =
            std::array::from_fn(|v| Vector::load(&power[v * T::LANES..]));
        let r: [T::Lanes; TOGETHER] = std::array::from_fn(|v| Vector::load(&ratio[v * T::LANES..]));
        for to in lanes.chunks_exact_mut(T::LANES) {
            let t = p[0].add(p[1]).add(p[2].add(p[3]));
            T::Lanes::load(to).add(t).store(to);
            for v in 0..TOGETHER {
                p[v] = p[v].mul(r[v]);
            }
        }
    }
}

/// Writes the scaled distance from `middle` of each sample within `far`, and returns how many.
fn near<T: Density>(x: &[T], middle: T, inv: T, far: T, z: &mut [T]) -> usize {
    let mut n = 0;
    for &v in x {
        let d = (v - middle) * inv;
        z[n] = d;
        n += usize::from(d.abs() <= far);
    }
    n
}

/// The value of each sample's power at the first grid point, and its growth per grid point.
fn start_powers<T: Density>(z: &[T], half: T, gap: T, shift: T, power: &mut [T], ratio: &mut [T]) {
    for (power, &z) in power.iter_mut().zip(z) {
        *power = ((T::f(-0.5) * z - half) * z + shift).exp_normal();
    }
    for (ratio, &z) in ratio.iter_mut().zip(z) {
        *ratio = (gap * z).exp_normal();
    }
}

/// Most grid points `gap` bandwidths apart in a stretch that keeps every factor in the number range.
fn longest_stretch<T: Density>(gap: T, points: usize) -> usize {
    let whole = T::f(2.0) * T::HALF;
    if gap > T::HALF {
        1
    } else if gap * T::usz(points - 1) <= whole {
        points
    } else {
        (whole / gap).to_f64() as usize + 1
    }
}

/// The density of the samples `x` with bandwidth `h`, or zero everywhere when `h` is not positive.
pub fn density<T: Density>(x: &[T], h: T, grid: Grid<T>, w: &mut Scratch<T>, out: &mut [T]) {
    out.fill(T::ZERO);
    if h.is_nan() || h <= T::ZERO || x.is_empty() {
        return;
    }
    let inv = T::ONE / h;
    let gap = grid.step * inv;
    // Stretches of equal length.
    let stretches = grid.points.div_ceil(longest_stretch::<T>(gap, grid.points));
    let len = grid.points.div_ceil(stretches);
    let reach = T::f(0.5) * T::usz(len - 1);
    let half = reach * gap;
    let far = half + T::REACH;
    // Splits the range of exponents evenly around zero.
    let shift = T::f(0.5) * (T::f(0.5) * far * far + half * far - T::f(0.5) * half * half);
    for (k, to) in w.table[..len].iter_mut().enumerate() {
        let u = T::usz(k) * gap - half;
        *to = (T::f(-0.5) * u * u - shift).exp_normal();
    }
    let scale = inv / (T::usz(x.len()) * T::f(SQRT_2PI));
    for (stretch, out) in out.chunks_mut(len).enumerate() {
        let middle = grid.low + grid.step * (T::usz(stretch * len) + reach);
        let n = near(x, middle, inv, far, &mut w.z);
        if n == 0 {
            continue;
        }
        start_powers(
            &w.z[..n],
            half,
            gap,
            shift,
            &mut w.power[..n],
            &mut w.ratio[..n],
        );
        // The unused lanes of the last group hold a zero.
        let full = n.next_multiple_of(TOGETHER * T::LANES);
        w.power[n..full].fill(T::ZERO);
        w.ratio[n..full].fill(T::ZERO);
        let lanes = &mut w.lanes[..out.len() * T::LANES];
        lanes.fill(T::ZERO);
        add_powers(&w.power[..full], &w.ratio[..full], lanes);
        let sums = lanes.chunks_exact(T::LANES).zip(&w.table);
        for (to, (sum, &factor)) in out.iter_mut().zip(sums) {
            *to = T::Lanes::load(sum).sum() * factor * scale;
        }
    }
}
