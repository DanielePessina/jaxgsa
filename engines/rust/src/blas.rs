//! The BLAS and LAPACK routines the kernels call: Accelerate on macOS, OpenBLAS on Linux.
//! The parameter conventions are those of the CBLAS interface and Fortran LAPACK.

extern "C" {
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
    pub fn cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );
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
    pub fn cblas_ssymm(
        order: i32,
        side: i32,
        uplo: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    pub fn dpotrf_(uplo: *const u8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);
    pub fn spotrf_(uplo: *const u8, n: *const i32, a: *mut f32, lda: *const i32, info: *mut i32);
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
    pub fn ssyev_(
        job: *const u8,
        uplo: *const u8,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        w: *mut f32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );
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
pub const NO_TRANS: i32 = 111;
pub const TRANS: i32 = 112;
pub const UPPER: i32 = 121;
pub const LOWER: i32 = 122;
pub const NON_UNIT: i32 = 131;
pub const LEFT: i32 = 141;
pub const QR_BLOCK: usize = 32;

use crate::real::Real;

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
    unsafe {
        T::cblas_gemm(
            ROW_MAJOR,
            ta,
            tb,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}

/// `y = a x` for a row-major `(m, n)` matrix `a`.
pub fn times_vector<T: Real>(m: usize, n: usize, a: &[T], x: &[T], y: &mut [T]) {
    unsafe {
        T::cblas_gemv(
            ROW_MAJOR,
            NO_TRANS,
            m as i32,
            n as i32,
            T::ONE,
            a.as_ptr(),
            n as i32,
            x.as_ptr(),
            1,
            T::ZERO,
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
    unsafe {
        T::cblas_syrk(
            ROW_MAJOR,
            LOWER,
            trans,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}

/// `c = a b` for a symmetric `(p, p)` matrix `a` and `b`, `c` with `p` rows of length `m`.
pub fn symmetric_product<T: Real>(a: &[T], p: usize, b: &[T], m: usize, c: &mut [T]) {
    unsafe {
        T::cblas_symm(
            ROW_MAJOR,
            LEFT,
            LOWER,
            p as i32,
            m as i32,
            T::ONE,
            a.as_ptr(),
            p as i32,
            b.as_ptr(),
            m as i32,
            T::ZERO,
            c.as_mut_ptr(),
            m as i32,
        );
    }
}

/// Replaces the lower triangle of the row-major `(p, p)` matrix `a` by its Cholesky factor.
pub fn cholesky<T: Real>(a: &mut [T], p: usize) -> bool {
    let uplo = [85u8];
    let size = [p as i32];
    let mut info = [0i32];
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
    unsafe {
        T::cblas_trsm(
            ROW_MAJOR,
            LEFT,
            uplo,
            trans,
            NON_UNIT,
            p as i32,
            m as i32,
            T::ONE,
            a.as_ptr(),
            p as i32,
            b.as_mut_ptr(),
            m as i32,
        );
    }
}

/// `r = l' r` for a lower triangular `l` and an upper triangular `r`, both `(p, p)`.
pub fn lift<T: Real>(l: &[T], r: &mut [T], p: usize) {
    unsafe {
        T::cblas_trmm(
            ROW_MAJOR,
            LEFT,
            LOWER,
            TRANS,
            NON_UNIT,
            p as i32,
            p as i32,
            T::ONE,
            l.as_ptr(),
            p as i32,
            r.as_mut_ptr(),
            p as i32,
        );
    }
}

/// Eigenvalues and eigenvectors of a symmetric `(p, p)` matrix `a` (rows of eigenvectors).
pub fn eigen<T: Real>(a: &mut [T], p: usize, w: &mut [T], work: &mut [T]) -> bool {
    let job = [86u8];
    let uplo = [85u8];
    let size = [p as i32];
    let len = [work.len() as i32];
    let mut info = [0i32];
    unsafe {
        T::lapack_syev(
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
    let mut work = crate::alloc::filled(p * QR_BLOCK, T::ZERO);
    let rows = [n as i32];
    let cols = [p as i32];
    let len = [work.len() as i32];
    let mut info = [0i32];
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
    let side = [76u8];
    let trans = [84u8];
    let mut work = crate::alloc::filled(m * QR_BLOCK + 65 * QR_BLOCK, T::ZERO);
    let rows = [n as i32];
    let cols = [m as i32];
    let k = [p as i32];
    let len = [work.len() as i32];
    let mut info = [0i32];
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
    let mut work = crate::alloc::filled(p * QR_BLOCK, T::ZERO);
    let rows = [n as i32];
    let cols = [p as i32];
    let len = [work.len() as i32];
    let mut info = [0i32];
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
