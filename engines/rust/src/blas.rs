//! The BLAS and LAPACK routines the kernels call: Accelerate on macOS, OpenBLAS on Linux
//! and Windows. SciPy's build of OpenBLAS puts `scipy_` before every name.
//! The parameter conventions are those of the CBLAS interface and Fortran LAPACK.

extern "C" {
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_dgemm"
    )]
    pub fn cblas_dgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_sgemm"
    )]
    pub fn cblas_sgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_dgemv"
    )]
    pub fn cblas_dgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        x: *const f64,
        incx: i32,
        beta: f64,
        y: *mut f64,
        incy: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_dtrsv"
    )]
    pub fn cblas_dtrsv(
        order: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        n: i32,
        a: *const f64,
        lda: i32,
        x: *mut f64,
        incx: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_dsyrk"
    )]
    pub fn cblas_dsyrk(
        order: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_ssyrk"
    )]
    pub fn cblas_ssyrk(
        order: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_dtrsm"
    )]
    pub fn cblas_dtrsm(
        order: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_strsm"
    )]
    pub fn cblas_strsm(
        order: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *mut f32,
        ldb: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_dtrmm"
    )]
    pub fn cblas_dtrmm(
        order: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_strmm"
    )]
    pub fn cblas_strmm(
        order: i32,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *mut f32,
        ldb: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_cblas_dsymm"
    )]
    pub fn cblas_dsymm(
        order: i32,
        side: i32,
        uplo: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_dpotrf_"
    )]
    pub fn dpotrf_(uplo: *const u8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_spotrf_"
    )]
    pub fn spotrf_(uplo: *const u8, n: *const i32, a: *mut f32, lda: *const i32, info: *mut i32);
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_dsyev_"
    )]
    pub fn dsyev_(
        job: *const u8,
        uplo: *const u8,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        w: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_dgeqrf_"
    )]
    pub fn dgeqrf_(
        rows: *const i32,
        cols: *const i32,
        a: *mut f64,
        lda: *const i32,
        tau: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_sgeqrf_"
    )]
    pub fn sgeqrf_(
        rows: *const i32,
        cols: *const i32,
        a: *mut f32,
        lda: *const i32,
        tau: *mut f32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_dormqr_"
    )]
    pub fn dormqr_(
        side: *const u8,
        trans: *const u8,
        rows: *const i32,
        cols: *const i32,
        k: *const i32,
        a: *const f64,
        lda: *const i32,
        tau: *const f64,
        c: *mut f64,
        ldc: *const i32,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_sormqr_"
    )]
    pub fn sormqr_(
        side: *const u8,
        trans: *const u8,
        rows: *const i32,
        cols: *const i32,
        k: *const i32,
        a: *const f32,
        lda: *const i32,
        tau: *const f32,
        c: *mut f32,
        ldc: *const i32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_dorgqr_"
    )]
    pub fn dorgqr_(
        rows: *const i32,
        cols: *const i32,
        k: *const i32,
        a: *mut f64,
        lda: *const i32,
        tau: *const f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );
    #[cfg_attr(
        any(target_os = "linux", target_os = "windows"),
        link_name = "scipy_sorgqr_"
    )]
    pub fn sorgqr_(
        rows: *const i32,
        cols: *const i32,
        k: *const i32,
        a: *mut f32,
        lda: *const i32,
        tau: *const f32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );
}

pub const ROW_MAJOR: i32 = 101;
pub const NON_UNIT: i32 = 131;
pub const LEFT: i32 = 141;
pub const QR_BLOCK: usize = 32;

use crate::alloc::filled;
use crate::matrix::need;
pub use crate::matrix::{LOWER, NO_TRANS, TRANS, UPPER};
use crate::real::Real;

/// Converts a matrix dimension to the 32-bit size BLAS and LAPACK take.
#[inline]
fn int(n: usize) -> i32 {
    i32::try_from(n).expect("matrix dimension exceeds BLAS")
}

/// `c = alpha op(a) op(b) + beta c` for row-major matrices.
#[allow(clippy::too_many_arguments)]
pub fn multiply<T: Real>(
    ta: i32,
    tb: i32,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: &[T],
    lda: usize,
    b: &[T],
    ldb: usize,
    beta: T,
    c: &mut [T],
    ldc: usize,
) {
    let (ar, ac) = if ta == NO_TRANS { (m, k) } else { (k, m) };
    let (br, bc) = if tb == NO_TRANS { (k, n) } else { (n, k) };
    need(a, ar, ac, lda);
    need(b, br, bc, ldb);
    need(c, m, n, ldc);
    // SAFETY: need() checked that every matrix fits its slice, and int() checked the dimensions.
    unsafe {
        T::cblas_gemm(
            ROW_MAJOR,
            ta,
            tb,
            int(m),
            int(n),
            int(k),
            alpha,
            a.as_ptr(),
            int(lda),
            b.as_ptr(),
            int(ldb),
            beta,
            c.as_mut_ptr(),
            int(ldc),
        );
    }
}

/// `y = a x` for a row-major `(m, n)` matrix `a`.
pub fn times_vector(m: usize, n: usize, a: &[f64], x: &[f64], y: &mut [f64]) {
    need(a, m, n, n);
    assert!(x.len() >= n && y.len() >= m, "vector slice is too short");
    // SAFETY: need() checked a, and the vector lengths were checked.
    unsafe {
        cblas_dgemv(
            ROW_MAJOR,
            NO_TRANS,
            int(m),
            int(n),
            1.0,
            a.as_ptr(),
            int(n),
            x.as_ptr(),
            1,
            0.0,
            y.as_mut_ptr(),
            1,
        );
    }
}

/// `c = alpha op(a) op(a)' + beta c` on and below the diagonal of `c`.
#[allow(clippy::too_many_arguments)]
pub fn gram<T: Real>(
    trans: i32,
    n: usize,
    k: usize,
    alpha: T,
    a: &[T],
    lda: usize,
    beta: T,
    c: &mut [T],
    ldc: usize,
) {
    let (ar, ac) = if trans == NO_TRANS { (n, k) } else { (k, n) };
    need(a, ar, ac, lda);
    need(c, n, n, ldc);
    // SAFETY: need() checked that a and c fit their slices.
    unsafe {
        T::cblas_syrk(
            ROW_MAJOR,
            LOWER,
            trans,
            int(n),
            int(k),
            alpha,
            a.as_ptr(),
            int(lda),
            beta,
            c.as_mut_ptr(),
            int(ldc),
        );
    }
}

/// `c = a b` for a symmetric `(p, p)` matrix `a` and `b`, `c` with `p` rows of length `m`.
pub fn symmetric_product(a: &[f64], p: usize, b: &[f64], m: usize, c: &mut [f64]) {
    need(a, p, p, p);
    need(b, p, m, m);
    need(c, p, m, m);
    // SAFETY: need() checked that every matrix fits its slice.
    unsafe {
        cblas_dsymm(
            ROW_MAJOR,
            LEFT,
            LOWER,
            int(p),
            int(m),
            1.0,
            a.as_ptr(),
            int(p),
            b.as_ptr(),
            int(m),
            0.0,
            c.as_mut_ptr(),
            int(m),
        );
    }
}

/// Replaces the lower triangle of the row-major `(p, p)` matrix `a` by its Cholesky factor.
pub fn cholesky<T: Real>(a: &mut [T], p: usize) -> bool {
    need(a, p, p, p);
    let uplo = [85u8];
    let size = [int(p)];
    let mut info = [0i32];
    // SAFETY: need() checked that a fits its slice.
    unsafe {
        T::lapack_potrf(
            uplo.as_ptr(),
            size.as_ptr(),
            a.as_mut_ptr(),
            size.as_ptr(),
            info.as_mut_ptr(),
        );
    }
    info[0] == 0
}

/// `b = op(a)^-1 b` for a triangular `(p, p)` matrix `a` and `(p, m)` right-hand sides `b`.
pub fn solve<T: Real>(uplo: i32, trans: i32, a: &[T], p: usize, b: &mut [T], m: usize) {
    need(a, p, p, p);
    need(b, p, m, m);
    // SAFETY: need() checked that a and b fit their slices.
    unsafe {
        T::cblas_trsm(
            ROW_MAJOR,
            LEFT,
            uplo,
            trans,
            NON_UNIT,
            int(p),
            int(m),
            T::ONE,
            a.as_ptr(),
            int(p),
            b.as_mut_ptr(),
            int(m),
        );
    }
}

/// `x = op(a)^-1 x` for a triangular `(p, p)` matrix `a`.
pub fn solve_vector(uplo: i32, trans: i32, a: &[f64], p: usize, x: &mut [f64]) {
    need(a, p, p, p);
    need(x, p, 1, 1);
    // SAFETY: need() checked that a and x fit their slices.
    unsafe {
        cblas_dtrsv(
            ROW_MAJOR,
            uplo,
            trans,
            NON_UNIT,
            int(p),
            a.as_ptr(),
            int(p),
            x.as_mut_ptr(),
            1,
        );
    }
}

/// `r = l' r` for a lower triangular `l` and an upper triangular `r`, both `(p, p)`.
pub fn lift<T: Real>(l: &[T], r: &mut [T], p: usize) {
    need(l, p, p, p);
    need(r, p, p, p);
    // SAFETY: need() checked that l and r fit their slices.
    unsafe {
        T::cblas_trmm(
            ROW_MAJOR,
            LEFT,
            LOWER,
            TRANS,
            NON_UNIT,
            int(p),
            int(p),
            T::ONE,
            l.as_ptr(),
            int(p),
            r.as_mut_ptr(),
            int(p),
        );
    }
}

/// Eigenvalues and eigenvectors of a symmetric `(p, p)` matrix `a` (rows of eigenvectors).
pub fn eigen(a: &mut [f64], p: usize, w: &mut [f64], work: &mut [f64]) -> bool {
    need(a, p, p, p);
    assert!(w.len() >= p, "eigenvalue slice is too short");
    assert!(work.len() >= 34 * p, "eigenvalue workspace is too short");
    let job = [86u8];
    let uplo = [85u8];
    let size = [int(p)];
    let len = [int(work.len())];
    let mut info = [0i32];
    // SAFETY: need() checked a; w and work lengths were checked.
    unsafe {
        dsyev_(
            job.as_ptr(),
            uplo.as_ptr(),
            size.as_ptr(),
            a.as_mut_ptr(),
            size.as_ptr(),
            w.as_mut_ptr(),
            work.as_mut_ptr(),
            len.as_ptr(),
            info.as_mut_ptr(),
        );
    }
    info[0] == 0
}

/// Replaces the `p` columns of length `n` in the rows of `a`, `(p, n)`, by their QR factorization.
pub fn householder<T: Real>(a: &mut [T], p: usize, n: usize, tau: &mut [T]) -> bool {
    need(a, p, n, n);
    assert!(tau.len() >= p, "QR scale slice is too short");
    let mut work = filled(p * QR_BLOCK, T::ZERO);
    let rows = [int(n)];
    let cols = [int(p)];
    let len = [int(work.len())];
    let mut info = [0i32];
    // SAFETY: need() checked a; tau and work lengths were checked.
    unsafe {
        T::lapack_geqrf(
            rows.as_ptr(),
            cols.as_ptr(),
            a.as_mut_ptr(),
            rows.as_ptr(),
            tau.as_mut_ptr(),
            work.as_mut_ptr(),
            len.as_ptr(),
            info.as_mut_ptr(),
        );
    }
    info[0] == 0
}

/// `b = Q' b` for the `m` columns in the rows of `b`, `(m, n)`, and the `Q` of [`householder`].
#[allow(clippy::too_many_arguments)]
pub fn apply_householder<T: Real>(
    a: &[T],
    p: usize,
    n: usize,
    tau: &[T],
    b: &mut [T],
    m: usize,
) -> bool {
    need(a, p, n, n);
    need(b, m, n, n);
    assert!(tau.len() >= p, "QR scale slice is too short");
    let side = [76u8];
    let trans = [84u8];
    let mut work = filled(m * QR_BLOCK + 65 * QR_BLOCK, T::ZERO);
    let rows = [int(n)];
    let cols = [int(m)];
    let k = [int(p)];
    let len = [int(work.len())];
    let mut info = [0i32];
    // SAFETY: need() checked a and b; tau and work lengths were checked.
    unsafe {
        T::lapack_ormqr(
            side.as_ptr(),
            trans.as_ptr(),
            rows.as_ptr(),
            cols.as_ptr(),
            k.as_ptr(),
            a.as_ptr(),
            rows.as_ptr(),
            tau.as_ptr(),
            b.as_mut_ptr(),
            rows.as_ptr(),
            work.as_mut_ptr(),
            len.as_ptr(),
            info.as_mut_ptr(),
        );
    }
    info[0] == 0
}

/// Replaces the result of [`householder`] by the first `p` columns of `Q`, in the rows of `a`.
pub fn form_householder<T: Real>(a: &mut [T], p: usize, n: usize, tau: &[T]) -> bool {
    need(a, p, n, n);
    assert!(tau.len() >= p, "QR scale slice is too short");
    let mut work = filled(p * QR_BLOCK, T::ZERO);
    let rows = [int(n)];
    let cols = [int(p)];
    let len = [int(work.len())];
    let mut info = [0i32];
    // SAFETY: need() checked a; tau and work lengths were checked.
    unsafe {
        T::lapack_orgqr(
            rows.as_ptr(),
            cols.as_ptr(),
            cols.as_ptr(),
            a.as_mut_ptr(),
            rows.as_ptr(),
            tau.as_ptr(),
            work.as_mut_ptr(),
            len.as_ptr(),
            info.as_mut_ptr(),
        );
    }
    info[0] == 0
}
