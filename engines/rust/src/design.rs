//! The Saltelli design that Sobol's point estimates and bootstrap share.

use crate::par;
use crate::real::Real;
use crate::rows::{add_centred, add_difference, add_difference_one, add_products};

/// A design of `n` groups, `d` inputs and `st` output slices. The outputs are row-major,
/// `(n * step, st)`, and each group holds the rows A, AB_1.., (BA_1..,) B.
#[derive(Clone, Copy)]
pub struct Design {
    pub n: usize,
    pub d: usize,
    pub st: usize,
    pub second: bool,
}

impl Design {
    pub fn step(self) -> usize {
        if self.second {
            2 * self.d + 2
        } else {
            self.d + 2
        }
    }

    pub fn pairs(self) -> usize {
        if self.second {
            self.d * (self.d - 1) / 2
        } else {
            0
        }
    }

    pub fn features(self) -> usize {
        2 + 2 * self.d + if self.second { 1 + self.pairs() } else { 0 }
    }

    pub fn indices(self) -> usize {
        2 * self.d + self.pairs()
    }

    fn sums(self) -> usize {
        4 + 3 * self.d
            + if self.second {
                self.d + self.pairs()
            } else {
                0
            }
    }

    pub fn valid(self, len: usize) -> bool {
        self.n > 0 && self.d > 0 && self.st > 0 && len == self.n * self.step() * self.st
    }
}

/// Outputs per task. The split depends on the data only, so results do not depend on threads.
const GRAIN: usize = 65536;
const MAX_TASKS: usize = 16;
/// Outputs per cache block, about half a megabyte.
const BLOCK: usize = 65536;
/// Slices handled together inside a cache block.
const TILE: usize = 256;

/// A provisional centre for each slice: the mean of up to 64 evenly spaced A outputs.
pub fn centres<T: Real>(y: &[T], g: Design) -> Vec<T> {
    let mut c = crate::alloc::filled(g.st, T::ZERO);
    let take = g.n.min(64);
    let take_t = T::usz(take);
    for i in 0..take {
        let row = i * (g.n / take) * g.step() * g.st;
        for s in 0..g.st {
            c[s] = c[s] + y[row + s] / take_t;
        }
    }
    c
}

/// Adds the groups `g0..g1` of a design with one output.
fn sum_one<T: Real>(y: &[T], g: Design, g0: usize, g1: usize, c: T, acc: &mut [T]) {
    let d = g.d;
    let step = g.step();
    let mut sum = crate::alloc::filled(d, T::ZERO);
    let mut cross = crate::alloc::filled(d, T::ZERO);
    let mut square = crate::alloc::filled(d, T::ZERO);
    let mut sa = T::ZERO;
    let mut sb = T::ZERO;
    let mut sq = T::ZERO;
    let mut sab = T::ZERO;
    for i in g0..g1 {
        let base = i * step;
        let a = y[base] - c;
        let b = y[base + step - 1] - c;
        sa = sa + a;
        sb = sb + b;
        sq = sq + a * a + b * b;
        sab = sab + a * b;
        add_difference_one(
            &mut sum,
            &mut cross,
            &mut square,
            y[base],
            b,
            &y[base + 1..base + d + 1],
        );
        if g.second {
            let ab = &y[base + 1..base + d + 1];
            let ba = &y[base + d + 1..base + 2 * d + 1];
            let mut p = 4 + 4 * d;
            for j in 0..d {
                let abj = ab[j] - c;
                let baj = ba[j] - c;
                acc[4 + 3 * d + j] = acc[4 + 3 * d + j] + baj;
                let mut k = j + 1;
                while k < d {
                    acc[p] = acc[p] + baj * (ab[k] - c) + abj * (ba[k] - c);
                    p += 1;
                    k += 1;
                }
            }
        }
    }
    acc[0] = sa;
    acc[1] = sb;
    acc[2] = sq;
    acc[3] = sab;
    for j in 0..d {
        acc[4 + j] = sum[j];
        acc[4 + d + j] = cross[j];
        acc[4 + 2 * d + j] = square[j];
    }
}

/// Adds the groups `g0..g1`, for the slices `lo..hi`, to the accumulator rows in `acc`.
#[allow(clippy::too_many_arguments)]
fn sum_tile<T: Real>(
    y: &[T],
    g: Design,
    g0: usize,
    g1: usize,
    lo: usize,
    hi: usize,
    centre: &[T],
    acc: &mut [T],
) {
    let d = g.d;
    let st = g.st;
    let step = g.step();
    let c = &centre[lo..hi];
    for i in g0..g1 {
        let r = i * step * st;
        let a = &y[r + lo..r + hi];
        let b = &y[r + (step - 1) * st + lo..r + (step - 1) * st + hi];
        add_centred(&mut acc[lo..hi], a, c);
        add_centred(&mut acc[st + lo..st + hi], b, c);
        add_products(&mut acc[2 * st + lo..2 * st + hi], a, a, b, b, c);
        for j in 0..d {
            let ab = &y[r + (j + 1) * st + lo..r + (j + 1) * st + hi];
            add_difference(acc, (4 + j) * st + lo, d * st, a, b, ab, c);
        }
        if g.second {
            for s in lo..hi {
                acc[3 * st + s] = acc[3 * st + s]
                    + (y[r + s] - centre[s]) * (y[r + (step - 1) * st + s] - centre[s]);
            }
            let mut p = (4 + 4 * d) * st;
            for j in 0..d {
                let abj = r + (j + 1) * st;
                let baj = abj + d * st;
                let o = (4 + 3 * d + j) * st;
                add_centred(&mut acc[o + lo..o + hi], &y[baj + lo..baj + hi], c);
                let mut k = j + 1;
                while k < d {
                    let abk = r + (k + 1) * st;
                    let bak = abk + d * st;
                    add_products(
                        &mut acc[p + lo..p + hi],
                        &y[baj + lo..baj + hi],
                        &y[abk + lo..abk + hi],
                        &y[abj + lo..abj + hi],
                        &y[bak + lo..bak + hi],
                        c,
                    );
                    p += st;
                    k += 1;
                }
            }
        }
    }
}

fn sum_groups<T: Real>(y: &[T], g: Design, g0: usize, g1: usize, c: &[T], acc: &mut [T]) {
    if g.st == 1 {
        sum_one(y, g, g0, g1, c[0], acc);
        return;
    }
    let block = (BLOCK / (g.step() * g.st)).max(1);
    let mut i = g0;
    while i < g1 {
        let e = g1.min(i + block);
        let mut lo = 0;
        while lo < g.st {
            let hi = g.st.min(lo + TILE);
            sum_tile(y, g, i, e, lo, hi, c, acc);
            lo = hi;
        }
        i = e;
    }
}

/// The accumulators of the whole design.
pub fn sums<T: Real>(y: &[T], g: Design, c: &[T]) -> Vec<T> {
    let len = g.sums() * g.st;
    let tasks = g.n.min((y.len() / GRAIN).clamp(1, MAX_TASKS));
    let mut acc = crate::alloc::filled(tasks * len, T::ZERO);
    if tasks == 1 {
        sum_groups(y, g, 0, g.n, c, &mut acc);
        return acc;
    }
    par::for_each_chunk(&mut acc, len, |t, part| {
        sum_groups(y, g, g.n * t / tasks, g.n * (t + 1) / tasks, c, part);
    });
    let mut total = crate::alloc::filled(len, T::ZERO);
    for t in 0..tasks {
        for i in 0..len {
            total[i] = total[i] + acc[t * len + i];
        }
    }
    total
}

/// Whether every A and B output of slice `s` is one value: the exact test for a zero variance.
pub fn is_constant<T: Real>(y: &[T], g: Design, s: usize) -> bool {
    let first = y[s];
    for i in 0..g.n {
        let r = i * g.step() * g.st + s;
        if y[r] != first || y[r + (g.step() - 1) * g.st] != first {
            return false;
        }
    }
    true
}

/// The mean of every design row of slice `s`, measured from the provisional centre.
pub fn mean_of<T: Real>(acc: &[T], g: Design, s: usize) -> T {
    let mut t = acc[s] * T::usz(g.d + 1) + acc[g.st + s];
    for j in 0..g.d {
        t = t + acc[(4 + j) * g.st + s];
        if g.second {
            t = t + acc[(4 + 3 * g.d + j) * g.st + s];
        }
    }
    t / T::usz(g.n * g.step())
}
