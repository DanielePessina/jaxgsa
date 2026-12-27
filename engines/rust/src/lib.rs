//! The compiled engine of jaxgsa. It exports each kernel as a C function: `gsa_*` in float64 and
//! `gsa32_*` in float32.
//!
//! Each C export is `unsafe` because it reads raw caller pointers; the Python loader passes NumPy
//! buffers valid for the stated lengths, and all other callers must do the same.
#![allow(clippy::missing_safety_doc)]
// The WebAssembly module for the studio exports only what the studio calls: four of the kernels here
// and those in web.rs. The rest of the engine then has no caller.
#![cfg_attr(target_arch = "wasm32", allow(dead_code, unused_macros))]

mod alloc;
#[cfg(not(target_arch = "wasm32"))]
mod blas;
mod boot;
mod borgonovo;
mod classes;
#[cfg(target_arch = "x86_64")]
mod cpu;
#[cfg(any(target_arch = "wasm32", test))]
mod dense;
mod design;
mod dgsm;
mod draws;
mod efast;
mod hdmr;
mod hsic;
mod intervals;
mod kde;
mod kucherenko;
mod matrix;
mod morris;
mod order;
mod ot;
mod ot1d;
mod par;
mod pawn;
mod pce;
mod point;
mod quant;
mod rank;
mod real;
mod rng;
mod rows;
mod scan;
mod series;
#[cfg(target_arch = "wasm32")]
mod surrogate;
mod vector;
mod vkoga;
#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(target_arch = "wasm32")]
use dense as blas;

use std::cell::Cell;

#[cfg(not(target_arch = "wasm32"))]
use crate::rng::random_word;

const PANIC: i32 = 1;
const NO_MEMORY: i32 = 2;

thread_local! {
    static LAST_TRAP: Cell<i32> = const { Cell::new(0) };
}

/// The trap code of the last call on this thread: 0 for no trap, [`PANIC`] or [`NO_MEMORY`].
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn jaxgsa_last_trap_code() -> i32 {
    LAST_TRAP.with(|c| c.get())
}

fn guard(f: impl FnOnce() -> i32) -> i32 {
    LAST_TRAP.with(|c| c.set(0));
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(cause) => {
            let no_memory = cause.is::<alloc::OutOfMemory>();
            LAST_TRAP.with(|c| c.set(if no_memory { NO_MEMORY } else { PANIC }));
            1
        }
    }
}

/// Forms a slice from a C pointer and length.
///
/// # Safety
/// `ptr` must be valid for `len` reads and aligned; when `len > 0` it must not be null.
unsafe fn as_slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        assert!(!ptr.is_null(), "null pointer with non-zero length");
        // SAFETY: the caller states that ptr is valid for len reads and aligned.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// Forms a mutable slice from a C pointer and length.
///
/// # Safety
/// `ptr` must be valid for `len` writes and aligned; when `len > 0` it must not be null. The range
/// must not overlap any other reference the call reads or writes.
unsafe fn as_slice_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        // SAFETY: a zero-length slice fits a dangling, aligned pointer.
        unsafe { std::slice::from_raw_parts_mut(std::ptr::NonNull::<T>::dangling().as_ptr(), 0) }
    } else {
        assert!(!ptr.is_null(), "null pointer with non-zero length");
        // SAFETY: the caller states that ptr is valid for len writes, aligned and unaliased.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

macro_rules! scan_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            ok: *mut u8,
            ok_len: usize,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                scan::scan(
                    as_slice(y, y_len),
                    n as usize,
                    as_slice_mut(ok, ok_len),
                    as_slice_mut(out, out_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
scan_export!(gsa_scan, f64);
#[cfg(not(target_arch = "wasm32"))]
scan_export!(gsa32_scan, f32);

macro_rules! spread_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            mean: *const $t,
            mean_len: usize,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                scan::spread(
                    as_slice(y, y_len),
                    n as usize,
                    as_slice(mean, mean_len),
                    as_slice_mut(out, out_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
spread_export!(gsa_spread, f64);
#[cfg(not(target_arch = "wasm32"))]
spread_export!(gsa32_spread, f32);

macro_rules! point_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            d: u64,
            st: u64,
            second: u32,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                point::point(
                    as_slice(y, y_len),
                    n as usize,
                    d as usize,
                    st as usize,
                    second == 1,
                    as_slice_mut(out, out_len),
                )
            })
        }
    };
}

point_export!(gsa_point, f64);
#[cfg(not(target_arch = "wasm32"))]
point_export!(gsa32_point, f32);

macro_rules! bootstrap_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            d: u64,
            st: u64,
            second: u32,
            r: u64,
            seed: u64,
            level: $t,
            out: *mut $t,
            out_len: usize,
            stats: *mut $t,
            stats_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                boot::bootstrap(
                    as_slice(y, y_len),
                    n as usize,
                    d as usize,
                    st as usize,
                    second == 1,
                    r as usize,
                    seed,
                    level,
                    as_slice_mut(out, out_len),
                    as_slice_mut(stats, stats_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
bootstrap_export!(gsa_bootstrap, f64);
#[cfg(not(target_arch = "wasm32"))]
bootstrap_export!(gsa32_bootstrap, f32);

macro_rules! draws_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            d: u64,
            st: u64,
            second: u32,
            counts: *const $t,
            counts_len: usize,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                boot::draws_of(
                    as_slice(y, y_len),
                    n as usize,
                    d as usize,
                    st as usize,
                    second == 1,
                    as_slice(counts, counts_len),
                    as_slice_mut(out, out_len),
                )
            })
        }
    };
}

draws_export!(gsa_draws, f64);
#[cfg(not(target_arch = "wasm32"))]
draws_export!(gsa32_draws, f32);

macro_rules! intervals_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            draws: *const $t,
            draws_len: usize,
            r: u64,
            tail: $t,
            normal: u32,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                intervals::intervals(
                    as_slice(draws, draws_len),
                    r as usize,
                    tail,
                    normal == 1,
                    as_slice_mut(out, out_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
intervals_export!(gsa_intervals, f64);
#[cfg(not(target_arch = "wasm32"))]
intervals_export!(gsa32_intervals, f32);

/// Draws the resamples `first..first + r`, `keep` rows out of `n` each, into `out`, `(r, keep)`.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_rows(
    seed: u64,
    first: u64,
    n: u64,
    keep: u64,
    shuffled: u32,
    out: *mut i32,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0
            || n > 0x7FFF_FFFF
            || keep == 0
            || !out_len.is_multiple_of(keep as usize)
            || (shuffled == 1 && keep > n)
        {
            return 1;
        }
        rng::draw_rows(seed, first, n, keep, shuffled, as_slice_mut(out, out_len));
        0
    })
}

/// Writes the seed of an independent stream for each number from 0.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub unsafe extern "C" fn gsa_seeds(seed: u64, out: *mut u64, out_len: usize) -> i32 {
    guard(|| unsafe {
        let out = as_slice_mut(out, out_len);
        for (i, value) in out.iter_mut().enumerate() {
            *value = random_word(seed, i as u64);
        }
        0
    })
}

/// Splits each resample into classes of equal size by each input.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_classes(
    x: *const f64,
    x_len: usize,
    n: u64,
    rows: *const i32,
    rows_len: usize,
    m: u64,
    width: u64,
    out: *mut i32,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        classes::classes(
            as_slice(x, x_len),
            n as usize,
            as_slice(rows, rows_len),
            m as usize,
            width as usize,
            as_slice_mut(out, out_len),
        )
    })
}

/// Puts each value in the class between two of the ascending edges.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub unsafe extern "C" fn gsa_bins(
    u: *const f64,
    u_len: usize,
    n: u64,
    edges: *const f64,
    edges_len: usize,
    out: *mut i32,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        classes::bins(
            as_slice(u, u_len),
            n as usize,
            as_slice(edges, edges_len),
            as_slice_mut(out, out_len),
        )
    })
}

macro_rules! borgonovo_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            cols: u64,
            reps: u64,
            d: u64,
            rows: *const i32,
            rows_len: usize,
            layout: *const u64,
            layout_len: usize,
            members: *const i32,
            members_len: usize,
            counts: *const i64,
            counts_len: usize,
            points: u64,
            factor: $t,
            tol: $t,
            floor: $t,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                borgonovo::borgonovo(
                    as_slice(y, y_len),
                    borgonovo::Delta {
                        n: n as usize,
                        cols: cols as usize,
                        reps: reps as usize,
                        d: d as usize,
                        points: points as usize,
                        factor,
                        tol,
                        floor,
                    },
                    as_slice(rows, rows_len),
                    as_slice(layout, layout_len),
                    as_slice(members, members_len),
                    as_slice(counts, counts_len),
                    as_slice_mut(out, out_len),
                )
            })
        }
    };
}

borgonovo_export!(gsa_borgonovo, f64);
#[cfg(not(target_arch = "wasm32"))]
borgonovo_export!(gsa32_borgonovo, f32);

/// The Morris measures on resamples of the trajectories.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_morris(
    y: *const f64,
    y_len: usize,
    after: *const i32,
    after_len: usize,
    before: *const i32,
    before_len: usize,
    delta: *const f64,
    delta_len: usize,
    factor: *const f64,
    factor_len: usize,
    rows: *const i32,
    rows_len: usize,
    d: u64,
    least: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        morris::morris(
            as_slice(y, y_len),
            as_slice(after, after_len),
            as_slice(before, before_len),
            as_slice(delta, delta_len),
            as_slice(factor, factor_len),
            as_slice(rows, rows_len),
            d as usize,
            least,
            as_slice_mut(out, out_len),
        )
    })
}

/// The PAWN indices on resamples of the rows.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_pawn(
    y: *const f64,
    y_len: usize,
    class: *const i32,
    class_len: usize,
    rows: *const i32,
    rows_len: usize,
    n: u64,
    classes: u64,
    statistic: u64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        pawn::pawn(
            as_slice(y, y_len),
            as_slice(class, class_len),
            as_slice(rows, rows_len),
            n as usize,
            classes as usize,
            statistic,
            as_slice_mut(out, out_len),
        )
    })
}

/// The rank estimates of the first-order indices on samples of rows.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_rank(
    y: *const f64,
    y_len: usize,
    x: *const f64,
    x_len: usize,
    rows: *const i32,
    rows_len: usize,
    n: u64,
    m: u64,
    least: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        rank::rank(
            as_slice(y, y_len),
            as_slice(x, x_len),
            as_slice(rows, rows_len),
            n as usize,
            m as usize,
            least,
            as_slice_mut(out, out_len),
        )
    })
}

/// The entropic transport cost of a point cloud onto each class, by Sinkhorn's iteration.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_ot(
    z: *const f64,
    z_len: usize,
    factors: *const f64,
    factors_len: usize,
    rows: *const i32,
    rows_len: usize,
    classes: *const i32,
    classes_len: usize,
    counts: *const i32,
    counts_len: usize,
    n: u64,
    max_iter: u64,
    workers: u64,
    standardize: u32,
    epsilon: f64,
    tol: f64,
    least: f64,
    out: *mut f64,
    out_len: usize,
    scale: *mut f64,
    scale_len: usize,
) -> i32 {
    guard(|| unsafe {
        ot::ot(
            as_slice(z, z_len),
            as_slice(factors, factors_len),
            as_slice(rows, rows_len),
            as_slice(classes, classes_len),
            as_slice(counts, counts_len),
            n as usize,
            workers as usize,
            standardize == 1,
            ot::Rule {
                epsilon,
                max_iter: max_iter as usize,
                tol,
            },
            least,
            as_slice_mut(out, out_len),
            as_slice_mut(scale, scale_len),
        )
    })
}

/// The transport indices of each output, by joining equal quantiles.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_ot1d(
    y: *const f64,
    y_len: usize,
    rows: *const i32,
    rows_len: usize,
    classes: *const i32,
    classes_len: usize,
    counts: *const i32,
    counts_len: usize,
    n: u64,
    d: u64,
    m: u64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        ot1d::ot1d(
            as_slice(y, y_len),
            as_slice(rows, rows_len),
            as_slice(classes, classes_len),
            as_slice(counts, counts_len),
            n as usize,
            d as usize,
            m as usize,
            as_slice_mut(out, out_len),
        )
    })
}

/// The eFAST indices of every search curve.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_efast(
    y: *const f64,
    y_len: usize,
    n: u64,
    d: u64,
    omega: u64,
    harmonics: u64,
    low: u64,
    least: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        efast::efast(
            as_slice(y, y_len),
            n as usize,
            d as usize,
            omega as usize,
            harmonics as usize,
            low as usize,
            least,
            as_slice_mut(out, out_len),
        )
    })
}

/// The Kucherenko indices on resamples of the base points.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_kucherenko(
    y: *const f64,
    y_len: usize,
    n: u64,
    s: u64,
    joint: u64,
    closed: *const i32,
    closed_len: usize,
    total: *const i32,
    total_len: usize,
    rows: *const i32,
    rows_len: usize,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        kucherenko::kucherenko(
            as_slice(y, y_len),
            n as usize,
            s as usize,
            joint as usize,
            as_slice(closed, closed_len),
            as_slice(total, total_len),
            as_slice(rows, rows_len),
            as_slice_mut(out, out_len),
        )
    })
}

/// The HSIC of each output with each input, the permutation counts and the total-index values.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_hsic(
    y: *const f64,
    y_len: usize,
    x: *const f64,
    x_len: usize,
    perms: *const i32,
    perms_len: usize,
    n: u64,
    d: u64,
    m: u64,
    b: u64,
    scale: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        hsic::hsic(
            as_slice(y, y_len),
            as_slice(x, x_len),
            as_slice(perms, perms_len),
            n as usize,
            d as usize,
            m as usize,
            b as usize,
            scale,
            as_slice_mut(out, out_len),
        )
    })
}

/// Which variables hold mostly near-equal values.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub unsafe extern "C" fn gsa_near_ties(
    x: *const f64,
    x_len: usize,
    n: u64,
    ratio: f64,
    out: *mut i32,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        hsic::near_ties(
            as_slice(x, x_len),
            n as usize,
            ratio,
            as_slice_mut(out, out_len),
        )
    })
}

/// The held-out squared errors of the VKOGA grid.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_vkoga_cv(
    x: *const f64,
    x_len: usize,
    y: *const f64,
    y_len: usize,
    fold: *const i32,
    fold_len: usize,
    gammas: *const f64,
    gammas_len: usize,
    ridges: *const f64,
    ridges_len: usize,
    folds: u64,
    cap: u64,
    workers: u64,
    tol_power: f64,
    tol_residual: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        vkoga::vkoga_cv(
            as_slice(x, x_len),
            as_slice(y, y_len),
            as_slice(fold, fold_len),
            as_slice(gammas, gammas_len),
            as_slice(ridges, ridges_len),
            folds as usize,
            workers as usize,
            vkoga::Rule {
                gamma: 0.0,
                cap: cap as usize,
                tol_power,
                tol_residual,
            },
            as_slice_mut(out, out_len),
        )
    })
}

/// The VKOGA surrogate at the rows of `u`, or its means over groups of rows.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_vkoga_eval(
    u: *const f64,
    u_len: usize,
    centres: *const f64,
    centres_len: usize,
    coef: *const f64,
    coef_len: usize,
    mean: *const f64,
    mean_len: usize,
    d: u64,
    group: u64,
    gamma: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        vkoga::vkoga_eval(
            as_slice(u, u_len),
            as_slice(centres, centres_len),
            as_slice(coef, coef_len),
            as_slice(mean, mean_len),
            d as usize,
            group as usize,
            gamma,
            as_slice_mut(out, out_len),
        )
    })
}

/// Fits the VKOGA surrogate: its centres and their coefficients.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_vkoga_fit(
    x: *const f64,
    x_len: usize,
    y: *const f64,
    y_len: usize,
    n: u64,
    gamma: f64,
    ridge: f64,
    tol_power: f64,
    tol_residual: f64,
    picks: *mut i32,
    picks_len: usize,
    coef: *mut f64,
    coef_len: usize,
) -> i32 {
    guard(|| unsafe {
        vkoga::vkoga_fit(
            as_slice(x, x_len),
            as_slice(y, y_len),
            n as usize,
            ridge,
            vkoga::Rule {
                gamma,
                cap: picks_len,
                tol_power,
                tol_residual,
            },
            as_slice_mut(picks, picks_len),
            as_slice_mut(coef, coef_len),
        )
    })
}

macro_rules! basis_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            x: *const $t,
            x_len: usize,
            centre: *const $t,
            centre_len: usize,
            width: *const $t,
            width_len: usize,
            alpha: *const $t,
            alpha_len: usize,
            beta: *const $t,
            beta_len: usize,
            degrees: *const i32,
            degrees_len: usize,
            phi: *mut $t,
            phi_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                pce::basis(
                    as_slice(x, x_len),
                    as_slice(centre, centre_len),
                    as_slice(width, width_len),
                    as_slice(alpha, alpha_len),
                    as_slice(beta, beta_len),
                    as_slice(degrees, degrees_len),
                    as_slice_mut(phi, phi_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
basis_export!(gsa_basis, f64);
#[cfg(not(target_arch = "wasm32"))]
basis_export!(gsa32_basis, f32);

macro_rules! pce_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            q: *const $t,
            q_len: usize,
            r0: *const $t,
            r0_len: usize,
            rows: *const i32,
            rows_len: usize,
            active: *const u8,
            active_len: usize,
            n: u64,
            p: u64,
            m: u64,
            d: u64,
            pairs: u64,
            ridge: $t,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                pce::pce(
                    as_slice(y, y_len),
                    as_slice(q, q_len),
                    as_slice(r0, r0_len),
                    as_slice(rows, rows_len),
                    as_slice(active, active_len),
                    n as usize,
                    p as usize,
                    m as usize,
                    d as usize,
                    pairs != 0,
                    ridge,
                    as_slice_mut(out, out_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
pce_export!(gsa_pce, f64);
#[cfg(not(target_arch = "wasm32"))]
pce_export!(gsa32_pce, f32);

macro_rules! pce_fit_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            phi: *const $t,
            phi_len: usize,
            active: *const u8,
            active_len: usize,
            n: u64,
            p: u64,
            m: u64,
            d: u64,
            pairs: u64,
            ridge: $t,
            c: *mut $t,
            c_len: usize,
            out: *mut $t,
            out_len: usize,
            q: *mut $t,
            q_len: usize,
            r0: *mut $t,
            r0_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                pce::pce_fit(
                    as_slice(y, y_len),
                    as_slice(phi, phi_len),
                    as_slice(active, active_len),
                    n as usize,
                    p as usize,
                    m as usize,
                    d as usize,
                    pairs != 0,
                    ridge,
                    as_slice_mut(c, c_len),
                    as_slice_mut(out, out_len),
                    as_slice_mut(q, q_len),
                    as_slice_mut(r0, r0_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
pce_fit_export!(gsa_pce_fit, f64);
#[cfg(not(target_arch = "wasm32"))]
pce_fit_export!(gsa32_pce_fit, f32);

/// Fits an HDMR expansion of order 1 or 2 on row resamples.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_hdmr(
    y: *const f64,
    y_len: usize,
    b: *const f64,
    b_len: usize,
    rows: *const i32,
    rows_len: usize,
    n: u64,
    m: u64,
    d: u64,
    m1: u64,
    sweeps: u64,
    ridge: f64,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        hdmr::hdmr(
            as_slice(y, y_len),
            as_slice(b, b_len),
            as_slice(rows, rows_len),
            n as usize,
            m as usize,
            d as usize,
            m1 as usize,
            sweeps as usize,
            ridge,
            as_slice_mut(out, out_len),
        )
    })
}

/// The B-spline bases of every row.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_hdmr_basis(
    x: *const f64,
    x_len: usize,
    n: u64,
    d: u64,
    intervals: u64,
    b: *mut f64,
    b_len: usize,
) -> i32 {
    guard(|| unsafe {
        hdmr::hdmr_basis(
            as_slice(x, x_len),
            n as usize,
            d as usize,
            intervals as usize,
            as_slice_mut(b, b_len),
        )
    })
}

/// Fits an HDMR expansion on the full sample.
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn gsa_hdmr_fit(
    y: *const f64,
    y_len: usize,
    b: *const f64,
    b_len: usize,
    n: u64,
    m: u64,
    d: u64,
    m1: u64,
    sweeps: u64,
    ridge: f64,
    losses: u32,
    c: *mut f64,
    c_len: usize,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        hdmr::hdmr_fit(
            as_slice(y, y_len),
            as_slice(b, b_len),
            n as usize,
            m as usize,
            d as usize,
            m1 as usize,
            sweeps as usize,
            ridge,
            losses != 0,
            as_slice_mut(c, c_len),
            as_slice_mut(out, out_len),
        )
    })
}

macro_rules! dgsm_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            jac: *const $t,
            jac_len: usize,
            rows: *const i32,
            rows_len: usize,
            poincare: *const $t,
            poincare_len: usize,
            spread: *const $t,
            spread_len: usize,
            n: u64,
            standardize: u32,
            out: *mut $t,
            out_len: usize,
            variances: *mut $t,
            variances_len: usize,
        ) -> i32 {
            guard(|| unsafe {
                dgsm::dgsm(
                    as_slice(y, y_len),
                    as_slice(jac, jac_len),
                    as_slice(rows, rows_len),
                    as_slice(poincare, poincare_len),
                    as_slice(spread, spread_len),
                    n as usize,
                    standardize != 0,
                    as_slice_mut(out, out_len),
                    as_slice_mut(variances, variances_len),
                )
            })
        }
    };
}

#[cfg(not(target_arch = "wasm32"))]
dgsm_export!(gsa_dgsm, f64);
#[cfg(not(target_arch = "wasm32"))]
dgsm_export!(gsa32_dgsm, f32);
