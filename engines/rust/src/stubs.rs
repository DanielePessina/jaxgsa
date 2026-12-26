//! The kernels that are not ported yet: they accept the C signature and return 1.

#![allow(unused_variables)]

use crate::guard;

type F = f64;
type F32 = f32;
type P<T> = *const T;
type Pm<T> = *mut T;

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_borgonovo(
    y: P<F>,
    y_len: usize,
    n: u64,
    cols: u64,
    reps: u64,
    d: u64,
    rows: P<i32>,
    rows_len: usize,
    layout: P<u64>,
    layout_len: usize,
    members: P<i32>,
    members_len: usize,
    sizes: P<i64>,
    sizes_len: usize,
    grid_size: u64,
    bw_factor: F,
    degenerate_tol: F,
    degenerate_bw: F,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa32_borgonovo(
    y: P<F32>,
    y_len: usize,
    n: u64,
    cols: u64,
    reps: u64,
    d: u64,
    rows: P<i32>,
    rows_len: usize,
    layout: P<u64>,
    layout_len: usize,
    members: P<i32>,
    members_len: usize,
    sizes: P<i64>,
    sizes_len: usize,
    grid_size: u64,
    bw_factor: F32,
    degenerate_tol: F32,
    degenerate_bw: F32,
    out: Pm<F32>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_bins(
    u: P<F>,
    u_len: usize,
    n: u64,
    edges: P<F>,
    edges_len: usize,
    out: Pm<i32>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_classes(
    x: P<F>,
    x_len: usize,
    n: u64,
    rows: P<i32>,
    rows_len: usize,
    n_classes: u64,
    pad: u64,
    out: Pm<i32>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_efast(
    y: P<F>,
    y_len: usize,
    n: u64,
    d: u64,
    omega: u64,
    harmonics: u64,
    low: u64,
    least: F,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_hsic(
    y: P<F>,
    y_len: usize,
    x: P<F>,
    x_len: usize,
    perms: P<i32>,
    perms_len: usize,
    n: u64,
    d: u64,
    m: u64,
    b: u64,
    bandwidth: F,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_near_ties(
    v: P<F>,
    v_len: usize,
    n: u64,
    ratio: F,
    out: Pm<i32>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_ot(
    z: P<F>,
    z_len: usize,
    factors: P<F>,
    factors_len: usize,
    rows: P<i32>,
    rows_len: usize,
    classes: P<i32>,
    classes_len: usize,
    counts: P<i32>,
    counts_len: usize,
    n: u64,
    max_iter: u64,
    workers: u64,
    standardize: u32,
    epsilon: F,
    tol: F,
    least: F,
    out: Pm<F>,
    out_len: usize,
    scale: Pm<F>,
    scale_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_ot1d(
    y: P<F>,
    y_len: usize,
    rows: P<i32>,
    rows_len: usize,
    classes: P<i32>,
    classes_len: usize,
    counts: P<i32>,
    counts_len: usize,
    n: u64,
    d: u64,
    m: u64,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_pawn(
    y: P<F>,
    y_len: usize,
    classes: P<i32>,
    classes_len: usize,
    rows: P<i32>,
    rows_len: usize,
    n: u64,
    n_classes: u64,
    code: u64,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn gsa_rank(
    y: P<F>,
    y_len: usize,
    x: P<F>,
    x_len: usize,
    rows: P<i32>,
    rows_len: usize,
    n: u64,
    m: u64,
    least: F,
    out: Pm<F>,
    out_len: usize,
) -> i32 {
    guard(|| 1)
}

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
