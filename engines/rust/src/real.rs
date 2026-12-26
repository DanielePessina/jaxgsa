//! The scalar type of the kernels: float64 or float32, with the constants and the BLAS calls of
//! each precision.

use std::ops::{Add, Div, Mul, Neg, Sub};

pub trait Real:
    Copy
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + PartialOrd
    + PartialEq
{
    const ZERO: Self;
    const ONE: Self;
    const NAN: Self;
    const INF: Self;
    const NEG_INF: Self;
    const MIN_POSITIVE: Self;
    const EPSILON: Self;
    const TINY_POINT: Self;
    const TINY_DRAW: Self;
    const VERY_LARGE: Self;
    const SCALE_DOWN: Self;
    const REFINE_BELOW: Self;
    const LOO_GATE: Self;
    const FIXED_RIDGE: Self;
    const RIDGE_LIMIT: Self;
    const LEVERAGE_GAP: Self;

    fn f(x: f64) -> Self;
    fn usz(x: usize) -> Self;
    fn to_f64(self) -> f64;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
    /// The sine and the cosine.
    fn sin_cos(self) -> (Self, Self);
    fn ln(self) -> Self;
    fn exp(self) -> Self;
    fn log2(self) -> Self;
    fn powf(self, e: f64) -> Self;
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    /// The larger number, ignoring NaN when the other is a number.
    fn max_num(self, o: Self) -> Self;
    fn min_num(self, o: Self) -> Self;
    /// The larger number, or NaN when either is NaN.
    fn max_nan(self, o: Self) -> Self;
    fn min_nan(self, o: Self) -> Self;
    fn clamp(self, lo: Self, hi: Self) -> Self;

    #[allow(clippy::too_many_arguments)]
    unsafe fn cblas_gemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: Self,
        a: *const Self,
        lda: i32,
        b: *const Self,
        ldb: i32,
        beta: Self,
        c: *mut Self,
        ldc: i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn cblas_gemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: Self,
        a: *const Self,
        lda: i32,
        x: *const Self,
        incx: i32,
        beta: Self,
        y: *mut Self,
        incy: i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn cblas_syrk(
        order: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: Self,
        a: *const Self,
        lda: i32,
        beta: Self,
        c: *mut Self,
        ldc: i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn cblas_trsm(
        order: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: Self,
        a: *const Self,
        lda: i32,
        b: *mut Self,
        ldb: i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn cblas_trmm(
        order: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: Self,
        a: *const Self,
        lda: i32,
        b: *mut Self,
        ldb: i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn cblas_symm(
        order: i32,
        side: i32,
        uplo: i32,
        m: i32,
        n: i32,
        alpha: Self,
        a: *const Self,
        lda: i32,
        b: *const Self,
        ldb: i32,
        beta: Self,
        c: *mut Self,
        ldc: i32,
    );
    unsafe fn lapack_potrf(
        uplo: *const u8,
        n: *const i32,
        a: *mut Self,
        lda: *const i32,
        info: *mut i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn lapack_syev(
        job: *const u8,
        uplo: *const u8,
        n: *const i32,
        a: *mut Self,
        lda: *const i32,
        w: *mut Self,
        work: *mut Self,
        lwork: *const i32,
        info: *mut i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn lapack_geqrf(
        rows: *const i32,
        cols: *const i32,
        a: *mut Self,
        lda: *const i32,
        tau: *mut Self,
        work: *mut Self,
        lwork: *const i32,
        info: *mut i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn lapack_ormqr(
        side: *const u8,
        trans: *const u8,
        rows: *const i32,
        cols: *const i32,
        k: *const i32,
        a: *const Self,
        lda: *const i32,
        tau: *const Self,
        c: *mut Self,
        ldc: *const i32,
        work: *mut Self,
        lwork: *const i32,
        info: *mut i32,
    );
    #[allow(clippy::too_many_arguments)]
    unsafe fn lapack_orgqr(
        rows: *const i32,
        cols: *const i32,
        k: *const i32,
        a: *mut Self,
        lda: *const i32,
        tau: *const Self,
        work: *mut Self,
        lwork: *const i32,
        info: *mut i32,
    );
}

macro_rules! impl_real {
    (
        $t:ty, $zero:expr, $one:expr, $nan:expr, $inf:expr, $neginf:expr, $minpos:expr,
        $eps:expr, $tiny_point:expr, $tiny_draw:expr, $very_large:expr, $scale_down:expr,
        $refine:expr, $loo_gate:expr, $fixed_ridge:expr, $ridge_limit:expr, $leverage_gap:expr,
        $gemm:ident, $gemv:ident, $syrk:ident, $trsm:ident, $trmm:ident, $symm:ident,
        $potrf:ident, $syev:ident, $geqrf:ident, $ormqr:ident, $orgqr:ident
    ) => {
        impl Real for $t {
            const ZERO: Self = $zero;
            const ONE: Self = $one;
            const NAN: Self = $nan;
            const INF: Self = $inf;
            const NEG_INF: Self = $neginf;
            const MIN_POSITIVE: Self = $minpos;
            const EPSILON: Self = $eps;
            const TINY_POINT: Self = $tiny_point;
            const TINY_DRAW: Self = $tiny_draw;
            const VERY_LARGE: Self = $very_large;
            const SCALE_DOWN: Self = $scale_down;
            const REFINE_BELOW: Self = $refine;
            const LOO_GATE: Self = $loo_gate;
            const FIXED_RIDGE: Self = $fixed_ridge;
            const RIDGE_LIMIT: Self = $ridge_limit;
            const LEVERAGE_GAP: Self = $leverage_gap;

            #[inline]
            fn f(x: f64) -> Self {
                x as $t
            }

            #[inline]
            fn usz(x: usize) -> Self {
                x as $t
            }

            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }

            #[inline]
            fn abs(self) -> Self {
                <$t>::abs(self)
            }

            #[inline]
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }

            #[inline]
            fn floor(self) -> Self {
                <$t>::floor(self)
            }

            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                <$t>::sin_cos(self)
            }

            #[inline]
            fn ln(self) -> Self {
                <$t>::ln(self)
            }

            #[inline]
            fn exp(self) -> Self {
                <$t>::exp(self)
            }

            #[inline]
            fn log2(self) -> Self {
                <$t>::log2(self)
            }

            #[inline]
            fn powf(self, e: f64) -> Self {
                <$t>::powf(self, e as $t)
            }

            #[inline]
            fn mul_add(self, a: Self, b: Self) -> Self {
                <$t>::mul_add(self, a, b)
            }

            #[inline]
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }

            #[inline]
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }

            #[inline]
            fn max_num(self, o: Self) -> Self {
                <$t>::max(self, o)
            }

            #[inline]
            fn min_num(self, o: Self) -> Self {
                <$t>::min(self, o)
            }

            #[inline]
            fn max_nan(self, o: Self) -> Self {
                if self.is_nan() || o.is_nan() {
                    <$t>::NAN
                } else if self < o {
                    o
                } else {
                    self
                }
            }

            #[inline]
            fn min_nan(self, o: Self) -> Self {
                if self.is_nan() || o.is_nan() {
                    <$t>::NAN
                } else if self > o {
                    o
                } else {
                    self
                }
            }

            #[inline]
            fn clamp(self, lo: Self, hi: Self) -> Self {
                if self < lo {
                    lo
                } else if self > hi {
                    hi
                } else {
                    self
                }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn cblas_gemm(
                order: i32,
                ta: i32,
                tb: i32,
                m: i32,
                n: i32,
                k: i32,
                alpha: Self,
                a: *const Self,
                lda: i32,
                b: *const Self,
                ldb: i32,
                beta: Self,
                c: *mut Self,
                ldc: i32,
            ) {
                unsafe {
                    crate::blas::$gemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
                }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn cblas_gemv(
                order: i32,
                trans: i32,
                m: i32,
                n: i32,
                alpha: Self,
                a: *const Self,
                lda: i32,
                x: *const Self,
                incx: i32,
                beta: Self,
                y: *mut Self,
                incy: i32,
            ) {
                unsafe {
                    crate::blas::$gemv(order, trans, m, n, alpha, a, lda, x, incx, beta, y, incy)
                }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn cblas_syrk(
                order: i32,
                uplo: i32,
                trans: i32,
                n: i32,
                k: i32,
                alpha: Self,
                a: *const Self,
                lda: i32,
                beta: Self,
                c: *mut Self,
                ldc: i32,
            ) {
                unsafe { crate::blas::$syrk(order, uplo, trans, n, k, alpha, a, lda, beta, c, ldc) }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn cblas_trsm(
                order: i32,
                side: i32,
                uplo: i32,
                trans: i32,
                diag: i32,
                m: i32,
                n: i32,
                alpha: Self,
                a: *const Self,
                lda: i32,
                b: *mut Self,
                ldb: i32,
            ) {
                unsafe {
                    crate::blas::$trsm(order, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb)
                }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn cblas_trmm(
                order: i32,
                side: i32,
                uplo: i32,
                trans: i32,
                diag: i32,
                m: i32,
                n: i32,
                alpha: Self,
                a: *const Self,
                lda: i32,
                b: *mut Self,
                ldb: i32,
            ) {
                unsafe {
                    crate::blas::$trmm(order, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb)
                }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn cblas_symm(
                order: i32,
                side: i32,
                uplo: i32,
                m: i32,
                n: i32,
                alpha: Self,
                a: *const Self,
                lda: i32,
                b: *const Self,
                ldb: i32,
                beta: Self,
                c: *mut Self,
                ldc: i32,
            ) {
                unsafe {
                    crate::blas::$symm(order, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
                }
            }

            unsafe fn lapack_potrf(
                uplo: *const u8,
                n: *const i32,
                a: *mut Self,
                lda: *const i32,
                info: *mut i32,
            ) {
                unsafe { crate::blas::$potrf(uplo, n, a, lda, info) }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn lapack_syev(
                job: *const u8,
                uplo: *const u8,
                n: *const i32,
                a: *mut Self,
                lda: *const i32,
                w: *mut Self,
                work: *mut Self,
                lwork: *const i32,
                info: *mut i32,
            ) {
                unsafe { crate::blas::$syev(job, uplo, n, a, lda, w, work, lwork, info) }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn lapack_geqrf(
                rows: *const i32,
                cols: *const i32,
                a: *mut Self,
                lda: *const i32,
                tau: *mut Self,
                work: *mut Self,
                lwork: *const i32,
                info: *mut i32,
            ) {
                unsafe { crate::blas::$geqrf(rows, cols, a, lda, tau, work, lwork, info) }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn lapack_ormqr(
                side: *const u8,
                trans: *const u8,
                rows: *const i32,
                cols: *const i32,
                k: *const i32,
                a: *const Self,
                lda: *const i32,
                tau: *const Self,
                c: *mut Self,
                ldc: *const i32,
                work: *mut Self,
                lwork: *const i32,
                info: *mut i32,
            ) {
                unsafe {
                    crate::blas::$ormqr(
                        side, trans, rows, cols, k, a, lda, tau, c, ldc, work, lwork, info,
                    )
                }
            }

            #[allow(clippy::too_many_arguments)]
            unsafe fn lapack_orgqr(
                rows: *const i32,
                cols: *const i32,
                k: *const i32,
                a: *mut Self,
                lda: *const i32,
                tau: *const Self,
                work: *mut Self,
                lwork: *const i32,
                info: *mut i32,
            ) {
                unsafe { crate::blas::$orgqr(rows, cols, k, a, lda, tau, work, lwork, info) }
            }
        }
    };
}

impl_real!(
    f64,
    0.0f64,
    1.0f64,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE,
    f64::EPSILON,
    1e-20f64,
    1e-9f64,
    3.940200619639448e115f64,
    2.191809349008403e-193f64,
    0.0f64,
    1e-6f64,
    0.0f64,
    1e5f64,
    1e-13f64,
    cblas_dgemm,
    cblas_dgemv,
    cblas_dsyrk,
    cblas_dtrsm,
    cblas_dtrmm,
    cblas_dsymm,
    dpotrf_,
    dsyev_,
    dgeqrf_,
    dormqr_,
    dorgqr_
);

impl_real!(
    f32,
    0.0f32,
    1.0f32,
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::MIN_POSITIVE,
    f32::EPSILON,
    1e-8f32,
    1e-2f32,
    281474976710656.0f32,
    8.271_806e-25_f32,
    1e-2f32,
    0.0f32,
    1e-8f32,
    100.0f32,
    5.9604645e-8f32,
    cblas_sgemm,
    cblas_sgemv,
    cblas_ssyrk,
    cblas_strsm,
    cblas_strmm,
    cblas_ssymm,
    spotrf_,
    ssyev_,
    sgeqrf_,
    sormqr_,
    sorgqr_
);

/// The power of two that brings `most`, which is not negative, to about 1. 1 for infinity and NaN.
/// Its inverse is also a normal number.
pub fn unit_of(most: f64) -> f64 {
    if !most.is_finite() {
        return 1.0;
    }
    let up = (2046 - (most.to_bits() >> 52).min(2045)).min(2045);
    f64::from_bits(up << 52)
}
