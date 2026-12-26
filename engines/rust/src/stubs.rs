//! The kernels that are not ported yet: they accept the C signature and return 1.

#![allow(unused_variables)]

use crate::guard;

type F = f64;
type P<T> = *const T;
type Pm<T> = *mut T;

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_vkoga_cv(
    x: P<F>,
    x_len: usize,
    y: P<F>,
    y_len: usize,
    fold: P<i32>,
    fold_len: usize,
    gammas: P<F>,
    gammas_len: usize,
    ridges: P<F>,
    ridges_len: usize,
    n_folds: u64,
    max_centers: u64,
    workers: u64,
    tol_power: F,
    tol_residual: F,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_vkoga_eval(
    u: P<F>,
    u_len: usize,
    centers: P<F>,
    centers_len: usize,
    coef: P<F>,
    coef_len: usize,
    mean: P<F>,
    mean_len: usize,
    d: u64,
    group: u64,
    gamma: F,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_vkoga_fit(
    x: P<F>,
    x_len: usize,
    y: P<F>,
    y_len: usize,
    n: u64,
    gamma: F,
    ridge: F,
    tol_power: F,
    tol_residual: F,
    picks: Pm<i32>,
    picks_len: usize,
    coef: Pm<F>,
    coef_len: usize,
) -> i32 {
    guard(|| 1)
}
