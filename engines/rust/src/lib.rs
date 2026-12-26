//! The compiled engine of jaxgsa, ported to Rust. The kernels export the C ABI of the Blood
//! kernels (`gsa_*` and `gsa32_*`), so the Python and TypeScript glue stay unchanged.

#![allow(dead_code, non_snake_case)]

mod blas;
mod boot;
mod design;
mod intervals;
mod par;
mod point;
mod quant;
mod real;
mod rng;
mod rows;
mod scan;

use std::cell::Cell;

use crate::rng::{draw_row, random_word, row_seed, shuffle_row};

thread_local! {
    static LAST_TRAP: Cell<i32> = const { Cell::new(0) };
}

/// The trap code of the last call on this thread. 0 means no trap.
#[no_mangle]
pub extern "C" fn blood_last_trap_code() -> i32 {
    LAST_TRAP.with(|c| c.get())
}

fn guard(f: impl FnOnce() -> i32) -> i32 {
    LAST_TRAP.with(|c| c.set(0));
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => {
            LAST_TRAP.with(|c| c.set(1));
            1
        }
    }
}

fn as_slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

fn as_slice_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        unsafe { std::slice::from_raw_parts_mut(std::ptr::NonNull::<T>::dangling().as_ptr(), 0) }
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

macro_rules! scan_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        pub extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            ok: *mut u8,
            ok_len: usize,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| {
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

scan_export!(gsa_scan, f64);
scan_export!(gsa32_scan, f32);

macro_rules! point_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        pub extern "C" fn $name(
            y: *const $t,
            y_len: usize,
            n: u64,
            d: u64,
            st: u64,
            second: u32,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| {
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
point_export!(gsa32_point, f32);

macro_rules! bootstrap_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn $name(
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
            guard(|| {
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

bootstrap_export!(gsa_bootstrap, f64);
bootstrap_export!(gsa32_bootstrap, f32);

macro_rules! draws_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub extern "C" fn $name(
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
            guard(|| {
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
draws_export!(gsa32_draws, f32);

macro_rules! intervals_export {
    ($name:ident, $t:ty) => {
        #[no_mangle]
        pub extern "C" fn $name(
            draws: *const $t,
            draws_len: usize,
            r: u64,
            tail: $t,
            normal: u32,
            out: *mut $t,
            out_len: usize,
        ) -> i32 {
            guard(|| {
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

intervals_export!(gsa_intervals, f64);
intervals_export!(gsa32_intervals, f32);

/// Draws the resamples `first..first + r`, `keep` rows out of `n` each, into `out`, `(r, keep)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_rows(
    seed: u64,
    first: u64,
    n: u64,
    keep: u64,
    shuffled: u32,
    out: *mut i32,
    out_len: usize,
) -> i32 {
    guard(|| {
        if n == 0
            || n > 0x7FFF_FFFF
            || keep == 0
            || out_len % keep as usize != 0
            || (shuffled == 1 && keep > n)
        {
            return 1;
        }
        let out = as_slice_mut(out, out_len);
        par::for_each_chunk(out, keep as usize, |t, row| {
            let own = row_seed(seed, first + t as u64);
            if shuffled == 1 {
                shuffle_row(own, n, row);
            } else {
                draw_row(own, n, row);
            }
        });
        0
    })
}

/// Writes the seed of an independent stream for each number from 0.
#[no_mangle]
pub extern "C" fn gsa_seeds(seed: u64, out: *mut u64, out_len: usize) -> i32 {
    guard(|| {
        let out = as_slice_mut(out, out_len);
        for (i, value) in out.iter_mut().enumerate() {
            *value = random_word(seed, i as u64);
        }
        0
    })
}

/// The kernels that are not ported yet: they accept the C signature and return 1.
mod stubs {
    #![allow(unused_variables)]
    use crate::guard;

    type F = f64;
    type F32 = f32;
    type P<T> = *const T;
    type Pm<T> = *mut T;

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_borgonovo(
        y: P<F>, y_len: usize, n: u64, cols: u64, reps: u64, d: u64,
        rows: P<i32>, rows_len: usize, layout: P<u64>, layout_len: usize,
        members: P<i32>, members_len: usize, sizes: P<i64>, sizes_len: usize,
        grid_size: u64, bw_factor: F, degenerate_tol: F, degenerate_bw: F,
        out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa32_borgonovo(
        y: P<F32>, y_len: usize, n: u64, cols: u64, reps: u64, d: u64,
        rows: P<i32>, rows_len: usize, layout: P<u64>, layout_len: usize,
        members: P<i32>, members_len: usize, sizes: P<i64>, sizes_len: usize,
        grid_size: u64, bw_factor: F32, degenerate_tol: F32, degenerate_bw: F32,
        out: Pm<F32>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_basis(
        x: P<F>, x_len: usize, centre: P<F>, centre_len: usize, width: P<F>,
        width_len: usize, alpha: P<F>, alpha_len: usize, beta: P<F>, beta_len: usize,
        degrees: P<i32>, degrees_len: usize, phi: Pm<F>, phi_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa32_basis(
        x: P<F32>, x_len: usize, centre: P<F32>, centre_len: usize, width: P<F32>,
        width_len: usize, alpha: P<F32>, alpha_len: usize, beta: P<F32>, beta_len: usize,
        degrees: P<i32>, degrees_len: usize, phi: Pm<F32>, phi_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_pce(
        y: P<F>, y_len: usize, q: P<F>, q_len: usize, r0: P<F>, r0_len: usize,
        rows: P<i32>, rows_len: usize, active: P<u8>, active_len: usize,
        n: u64, p: u64, m: u64, d: u64, pairs: u64, ridge: F,
        out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa32_pce(
        y: P<F32>, y_len: usize, q: P<F32>, q_len: usize, r0: P<F32>, r0_len: usize,
        rows: P<i32>, rows_len: usize, active: P<u8>, active_len: usize,
        n: u64, p: u64, m: u64, d: u64, pairs: u64, ridge: F32,
        out: Pm<F32>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_pce_fit(
        y: P<F>, y_len: usize, phi: P<F>, phi_len: usize, active: P<u8>, active_len: usize,
        n: u64, p: u64, m: u64, d: u64, pairs: u64, ridge: F,
        c: Pm<F>, c_len: usize, out: Pm<F>, out_len: usize, q: Pm<F>, q_len: usize,
        r0: Pm<F>, r0_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa32_pce_fit(
        y: P<F32>, y_len: usize, phi: P<F32>, phi_len: usize, active: P<u8>, active_len: usize,
        n: u64, p: u64, m: u64, d: u64, pairs: u64, ridge: F32,
        c: Pm<F32>, c_len: usize, out: Pm<F32>, out_len: usize, q: Pm<F32>, q_len: usize,
        r0: Pm<F32>, r0_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_bins(
        u: P<F>, u_len: usize, n: u64, edges: P<F>, edges_len: usize,
        out: Pm<i32>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_classes(
        x: P<F>, x_len: usize, n: u64, rows: P<i32>, rows_len: usize,
        n_classes: u64, pad: u64, out: Pm<i32>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_efast(
        y: P<F>, y_len: usize, n: u64, d: u64, omega: u64, harmonics: u64, low: u64,
        least: F, out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_hdmr(
        y: P<F>, y_len: usize, b: P<F>, b_len: usize, rows: P<i32>, rows_len: usize,
        n: u64, m: u64, d: u64, m1: u64, sweeps: u64, ridge: F,
        out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_hdmr_basis(
        x: P<F>, x_len: usize, n: u64, d: u64, intervals: u64,
        b: Pm<F>, b_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_hdmr_fit(
        y: P<F>, y_len: usize, b: P<F>, b_len: usize, n: u64, m: u64, d: u64, m1: u64,
        sweeps: u64, ridge: F, losses: u32, c: Pm<F>, c_len: usize,
        out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_hsic(
        y: P<F>, y_len: usize, x: P<F>, x_len: usize, perms: P<i32>, perms_len: usize,
        n: u64, d: u64, m: u64, b: u64, bandwidth: F, out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_morris(
        y: P<F>, y_len: usize, after: P<i32>, after_len: usize, before: P<i32>,
        before_len: usize, delta: P<F>, delta_len: usize, factor: P<F>,
        factor_len: usize, rows: P<i32>, rows_len: usize, d: u64, least: F,
        out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_near_ties(
        v: P<F>, v_len: usize, n: u64, ratio: F, out: Pm<i32>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_ot(
        z: P<F>, z_len: usize, factors: P<F>, factors_len: usize, rows: P<i32>,
        rows_len: usize, classes: P<i32>, classes_len: usize, counts: P<i32>,
        counts_len: usize, n: u64, max_iter: u64, workers: u64, standardize: u32,
        epsilon: F, tol: F, least: F, out: Pm<F>, out_len: usize, scale: Pm<F>, scale_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_ot1d(
        y: P<F>, y_len: usize, rows: P<i32>, rows_len: usize, classes: P<i32>,
        classes_len: usize, counts: P<i32>, counts_len: usize, n: u64, d: u64, m: u64,
        out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_pawn(
        y: P<F>, y_len: usize, classes: P<i32>, classes_len: usize, rows: P<i32>,
        rows_len: usize, n: u64, n_classes: u64, code: u64, out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_rank(
        y: P<F>, y_len: usize, x: P<F>, x_len: usize, rows: P<i32>, rows_len: usize,
        n: u64, m: u64, least: F, out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_vkoga_cv(
        x: P<F>, x_len: usize, y: P<F>, y_len: usize, fold: P<i32>, fold_len: usize,
        gammas: P<F>, gammas_len: usize, ridges: P<F>, ridges_len: usize, n_folds: u64,
        max_centers: u64, workers: u64, tol_power: F, tol_residual: F, out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_vkoga_eval(
        u: P<F>, u_len: usize, centers: P<F>, centers_len: usize, coef: P<F>, coef_len: usize,
        mean: P<F>, mean_len: usize, d: u64, group: u64, gamma: F, out: Pm<F>, out_len: usize,
    ) -> i32 {
        guard(|| 1)
    }

    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    pub extern "C" fn gsa_vkoga_fit(
        x: P<F>, x_len: usize, y: P<F>, y_len: usize, n: u64, gamma: F, ridge: F,
        tol_power: F, tol_residual: F, picks: Pm<i32>, picks_len: usize,
        coef: Pm<F>, coef_len: usize,
    ) -> i32 {
        guard(|| 1)
    }
}
