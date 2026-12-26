//! Vector loops over rows of output slices.

use crate::real::Real;

/// `to = value`.
#[inline]
pub fn fill<T: Real>(to: &mut [T], value: T) {
    to.fill(value);
}

/// `to = from` for the common length.
#[inline]
pub fn copy<T: Real>(from: &[T], to: &mut [T]) {
    to.copy_from_slice(from);
}

/// `acc += x - c`.
#[inline]
pub fn add_centred<T: Real>(acc: &mut [T], x: &[T], c: &[T]) {
    let w = acc.len();
    let v = w / 4 * 4;
    let mut s = 0;
    while s < v {
        for k in 0..4 {
            let i = s + k;
            acc[i] = acc[i] + (x[i] - c[i]);
        }
        s += 4;
    }
    while s < w {
        acc[s] = acc[s] + (x[s] - c[s]);
        s += 1;
    }
}

/// `acc += (x - c) * (y - c) + (p - c) * (q - c)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn add_products<T: Real>(acc: &mut [T], x: &[T], y: &[T], p: &[T], q: &[T], c: &[T]) {
    let w = acc.len();
    let v = w / 4 * 4;
    let mut s = 0;
    while s < v {
        for k in 0..4 {
            let i = s + k;
            let vc = c[i];
            let t = (x[i] - vc).mul_add(y[i] - vc, acc[i]);
            acc[i] = (p[i] - vc).mul_add(q[i] - vc, t);
        }
        s += 4;
    }
    while s < w {
        acc[s] = acc[s] + (x[s] - c[s]) * (y[s] - c[s]) + (p[s] - c[s]) * (q[s] - c[s]);
        s += 1;
    }
}

/// With `e = ab - a`, over three rows of `acc` that start at `at` and lie `gap` apart:
/// `row0 += e`, `row1 += (b - c) * e`, `row2 += e * e`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn add_difference<T: Real>(
    acc: &mut [T],
    at: usize,
    gap: usize,
    a: &[T],
    b: &[T],
    ab: &[T],
    c: &[T],
) {
    let w = a.len();
    let v = w / 4 * 4;
    let mut s = 0;
    while s < v {
        for k in 0..4 {
            let i = s + k;
            let e = ab[i] - a[i];
            let vb = b[i] - c[i];
            let o = at + i;
            acc[o] = acc[o] + e;
            acc[o + gap] = vb.mul_add(e, acc[o + gap]);
            acc[o + 2 * gap] = e.mul_add(e, acc[o + 2 * gap]);
        }
        s += 4;
    }
    while s < w {
        let e = ab[s] - a[s];
        acc[at + s] = acc[at + s] + e;
        acc[at + gap + s] = acc[at + gap + s] + (b[s] - c[s]) * e;
        acc[at + 2 * gap + s] = acc[at + 2 * gap + s] + e * e;
        s += 1;
    }
}

/// `out = (b - c) * (ab - a)`.
#[inline]
pub fn set_cross<T: Real>(out: &mut [T], a: &[T], b: &[T], ab: &[T], c: &[T]) {
    for s in 0..out.len() {
        out[s] = (b[s] - c[s]) * (ab[s] - a[s]);
    }
}

/// `out = (ab - a) ^ 2`.
#[inline]
pub fn set_square<T: Real>(out: &mut [T], a: &[T], ab: &[T]) {
    for s in 0..out.len() {
        let e = ab[s] - a[s];
        out[s] = e * e;
    }
}

/// The difference loop of `add_difference` for one output, where the vector runs over the inputs.
#[inline]
pub fn add_difference_one<T: Real>(
    sum: &mut [T],
    cross: &mut [T],
    square: &mut [T],
    a: T,
    bc: T,
    ab: &[T],
) {
    let d = ab.len();
    let v = d / 4 * 4;
    let mut j = 0;
    while j < v {
        for k in 0..4 {
            let i = j + k;
            let e = ab[i] - a;
            sum[i] = sum[i] + e;
            cross[i] = bc.mul_add(e, cross[i]);
            square[i] = e.mul_add(e, square[i]);
        }
        j += 4;
    }
    while j < d {
        let e = ab[j] - a;
        sum[j] = sum[j] + e;
        cross[j] = cross[j] + bc * e;
        square[j] = square[j] + e * e;
        j += 1;
    }
}

/// `sum(x)`.
pub fn sum_of<T: Real>(x: &[T]) -> T {
    let v = x.len() / 4 * 4;
    let mut lane = [T::ZERO; 4];
    let mut s = 0;
    while s < v {
        for k in 0..4 {
            lane[k] = lane[k] + x[s + k];
        }
        s += 4;
    }
    let mut total = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    while s < x.len() {
        total = total + x[s];
        s += 1;
    }
    total
}

/// `sum((x - c)^2)`.
pub fn sum_squares<T: Real>(x: &[T], c: T) -> T {
    let v = x.len() / 4 * 4;
    let mut lane = [T::ZERO; 4];
    let mut s = 0;
    while s < v {
        for k in 0..4 {
            let e = x[s + k] - c;
            lane[k] = e.mul_add(e, lane[k]);
        }
        s += 4;
    }
    let mut total = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    while s < x.len() {
        let e = x[s] - c;
        total = total + e * e;
        s += 1;
    }
    total
}
