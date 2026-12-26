//! The exports that only the studio calls, through `web/src/index.ts`. They have the names and the
//! arguments of the Blood module for the studio.
//!
//! WebAssembly cannot catch a panic. It stops the call with a trap, and the TypeScript code then
//! starts a new instance of the module.

use std::alloc::{alloc, dealloc, Layout};

use crate::morris::shrink_effects;
use crate::rows::{sum_of, sum_squares};
use crate::surrogate::{surrogate, surrogate_draws, Terms};
use crate::{as_slice, as_slice_mut};

/// The alignment of all memory for the caller. It covers every type and a SIMD vector.
const ALIGN: usize = 16;

/// Returns the address of `bytes` new bytes, or 0 when there is no memory or `align` is above 16.
#[no_mangle]
pub extern "C" fn blood_alloc(bytes: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(bytes.max(1), ALIGN) {
        // SAFETY: the size is not zero.
        Ok(layout) if align <= ALIGN => unsafe { alloc(layout) },
        _ => std::ptr::null_mut(),
    }
}

/// Gives back memory of `blood_alloc`. `bytes` is the size that was asked for.
#[no_mangle]
pub unsafe extern "C" fn blood_free(at: *mut u8, bytes: usize) {
    if at.is_null() {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(bytes.max(1), ALIGN) {
        // SAFETY: the caller states that blood_alloc returned `at` for this size.
        unsafe { dealloc(at, layout) }
    }
}

fn all_equal(y: &[f64]) -> bool {
    y.iter().all(|&v| v == y[0])
}

/// `scale / total`, or NaN for a constant sample and for a total that has lost its digits.
fn inverse(scale: f64, total: f64, constant: bool) -> f64 {
    if constant || total.is_nan() || total < f64::MIN_POSITIVE {
        f64::NAN
    } else {
        scale / total
    }
}

/// Elementary effects `(y[map[after]] - y[map[before]]) / delta`, each `(r, d)`. `out` receives
/// their mean, the mean of their sizes and their sample deviation, each of length `d`. Returns 0, or
/// 1 when a size does not match.
fn morris(
    y: &[f64],
    map: &[i32],
    after: &[i32],
    before: &[i32],
    delta: &[f64],
    d: usize,
    out: &mut [f64],
) -> i32 {
    if d == 0
        || delta.is_empty()
        || !delta.len().is_multiple_of(d)
        || after.len() != delta.len()
        || before.len() != delta.len()
        || out.len() != 3 * d
    {
        return 1;
    }
    let count = (delta.len() / d) as f64;
    let value = |row: i32| y[map[row as usize] as usize];
    for j in 0..d {
        let mut effect: Vec<f64> = (j..delta.len())
            .step_by(d)
            .map(|at| (value(after[at]) - value(before[at])) / delta[at])
            .collect();
        let scale = shrink_effects(&mut effect);
        let mean = sum_of(&effect) / count;
        out[j] = mean / scale;
        out[d + j] = effect.iter().map(|e| e.abs()).sum::<f64>() / count / scale;
        out[2 * d + j] = (sum_squares(&effect, mean) / (count - 1.0)).sqrt() / scale;
    }
    0
}

/// `y` holds `2 d + 1` blocks of `n` outputs: the joint sample, then per input the block that shares
/// only this input with it, then per input the block that shares all others. `out` receives S1 and
/// ST, each of length `d`, and the variance. Returns 0, or 1 when a size does not match.
fn kucherenko(y: &[f64], d: usize, out: &mut [f64]) -> i32 {
    let blocks = 2 * d + 1;
    if d == 0 || y.is_empty() || !y.len().is_multiple_of(blocks) || out.len() != blocks {
        return 1;
    }
    let n = y.len() / blocks;
    let (joint, rest) = y.split_at(n);
    let (firsts, totals) = rest.split_at(d * n);
    let count = n as f64;
    let mean = sum_of(joint) / count;
    let var = sum_squares(joint, mean) / count;
    let inv = inverse(1.0, var, all_equal(joint));
    for j in 0..d {
        let (first, total) = (&firsts[j * n..][..n], &totals[j * n..][..n]);
        let own = sum_of(first) / count;
        let (mut cross, mut change) = (0.0, 0.0);
        for i in 0..n {
            cross += (joint[i] - mean) * (first[i] - own);
            change += (joint[i] - total[i]) * (joint[i] - total[i]);
        }
        out[j] = cross / count * inv;
        out[d + j] = 0.5 * change / count * inv;
    }
    out[2 * d] = var;
    0
}

/// `|sum y[r] exp(-2 pi i k r / n)|^2`, where `turn` holds the cosine and the sine of `n` steps.
fn power(y: &[f64], k: usize, turn: &[(f64, f64)]) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    let mut at = 0;
    for v in y {
        let (sin, cos) = turn[at];
        re += v * cos;
        im += v * sin;
        at += k;
        if at >= turn.len() {
            at -= turn.len();
        }
    }
    re * re + im * im
}

/// `y`, `(d, n)`, holds one search curve per input. The input of a curve moves at the frequency
/// `omega`, and the others at `low` or less. `out` receives S1, the share of the variance at `omega`
/// and its first `harmonics` multiples, and ST, the share above `low`. Returns 0, or 1 when a size
/// does not match.
///
/// Only these few frequencies are needed, and Parseval's theorem gives the whole variance, so there
/// is no fast Fourier transform.
fn efast(y: &[f64], n: usize, omega: usize, harmonics: usize, low: usize, out: &mut [f64]) -> i32 {
    if n == 0
        || y.is_empty()
        || !y.len().is_multiple_of(n)
        || omega.checked_mul(harmonics).is_none_or(|most| most >= n)
        || low >= n
        || out.len() != 2 * (y.len() / n)
    {
        return 1;
    }
    let step = 2.0 * std::f64::consts::PI / n as f64;
    let turn: Vec<(f64, f64)> = (0..n).map(|r| (step * r as f64).sin_cos()).collect();
    let (firsts, totals) = out.split_at_mut(y.len() / n);
    for ((curve, first), total) in y.chunks_exact(n).zip(firsts).zip(totals) {
        let mean = sum_of(curve) / n as f64;
        let own: Vec<f64> = curve.iter().map(|v| v - mean).collect();
        let whole = n as f64 * sum_squares(&own, 0.0);
        let inv = inverse(2.0, whole, all_equal(curve));
        let sum = |most: usize, by: usize| -> f64 {
            (1..=most).map(|p| power(&own, p * by, &turn)).sum()
        };
        *first = sum(harmonics, omega) * inv;
        *total = 1.0 - sum(low, 1) * inv;
    }
    0
}

/// The Morris measures of one output.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_morris(
    y: *const f64,
    y_len: usize,
    map: *const i32,
    map_len: usize,
    after: *const i32,
    after_len: usize,
    before: *const i32,
    before_len: usize,
    delta: *const f64,
    delta_len: usize,
    d: u64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    unsafe {
        morris(
            as_slice(y, y_len),
            as_slice(map, map_len),
            as_slice(after, after_len),
            as_slice(before, before_len),
            as_slice(delta, delta_len),
            d as usize,
            as_slice_mut(out, out_len),
        )
    }
}

/// The indices of a Kucherenko design for one output.
#[no_mangle]
pub unsafe extern "C" fn gsa_kucherenko(
    y: *const f64,
    y_len: usize,
    d: u64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    unsafe { kucherenko(as_slice(y, y_len), d as usize, as_slice_mut(out, out_len)) }
}

/// The indices of the search curves of one output.
#[no_mangle]
pub unsafe extern "C" fn gsa_efast(
    y: *const f64,
    y_len: usize,
    n: u64,
    omega: u64,
    harmonics: u64,
    low: u64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    unsafe {
        efast(
            as_slice(y, y_len),
            n as usize,
            omega as usize,
            harmonics as usize,
            low as usize,
            as_slice_mut(out, out_len),
        )
    }
}

/// The polynomial chaos fit of the outputs of one design.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_surrogate(
    x: *const f64,
    x_len: usize,
    y: *const f64,
    y_len: usize,
    hermite: *const i32,
    hermite_len: usize,
    index: *const i32,
    index_len: usize,
    degree: u64,
    ridge: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    unsafe {
        let terms = Terms {
            x: as_slice(x, x_len),
            hermite: as_slice(hermite, hermite_len),
            index: as_slice(index, index_len),
            degree: degree as usize,
        };
        surrogate(terms, as_slice(y, y_len), ridge, as_slice_mut(out, out_len))
    }
}

/// The polynomial chaos fits of resamples.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_surrogate_draws(
    x: *const f64,
    x_len: usize,
    y: *const f64,
    y_len: usize,
    hermite: *const i32,
    hermite_len: usize,
    index: *const i32,
    index_len: usize,
    degree: u64,
    ridge: f64,
    rows: *const i32,
    rows_len: usize,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    unsafe {
        let terms = Terms {
            x: as_slice(x, x_len),
            hermite: as_slice(hermite, hermite_len),
            index: as_slice(index, index_len),
            degree: degree as usize,
        };
        surrogate_draws(
            terms,
            as_slice(y, y_len),
            ridge,
            as_slice(rows, rows_len),
            as_slice_mut(out, out_len),
        )
    }
}
