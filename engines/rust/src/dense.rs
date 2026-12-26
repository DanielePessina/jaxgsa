//! The routines of `blas.rs` in plain Rust, on one thread, for WebAssembly, where there is no BLAS
//! or LAPACK. Every function has the arguments and the result of its namesake there.
//!
//! [`multiply`] packs both matrices and works on tiles of four by four. The factorizations and the
//! triangular solves work on blocks and leave most of the work to it.

use crate::alloc::{copied, filled};
use crate::real::Real;

pub const NO_TRANS: i32 = 111;
pub const TRANS: i32 = 112;
pub const UPPER: i32 = 121;
pub const LOWER: i32 = 122;

/// Rows and columns of a tile.
const TILE: usize = 4;
/// Terms of each sum that are packed at a time.
const DEPTH: usize = 256;
/// Rows of `a` and columns of `b` that are packed at a time.
const ROWS: usize = 64;
const COLS: usize = 1024;
/// Rows that the factorizations and the triangular solves take at a time.
const BLOCK: usize = 32;
/// Rotations per eigenvalue before the search stops without a result.
const ROTATIONS: usize = 60;

/// Asserts that a row-major matrix of `rows` rows and `cols` columns with leading dimension `ld`
/// fits its slice.
fn need<T>(slice: &[T], rows: usize, cols: usize, ld: usize) {
    if rows == 0 || cols == 0 {
        return;
    }
    assert!(
        ld >= cols,
        "leading dimension is smaller than the column count"
    );
    let len = (rows - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(cols))
        .expect("matrix size overflows");
    assert!(slice.len() >= len, "matrix slice is too short");
}

/// The part of `a` from row `i` and column `j` of `op(a)`.
fn part<T>(trans: i32, a: &[T], ld: usize, i: usize, j: usize) -> &[T] {
    let at = if trans == NO_TRANS {
        i * ld + j
    } else {
        j * ld + i
    };
    &a[at..]
}

/// `sum(x y)`.
pub fn dot<T: Real>(x: &[T], y: &[T]) -> T {
    let y = &y[..x.len()];
    let (x4, x_rest) = x.as_chunks::<TILE>();
    let (y4, y_rest) = y.as_chunks::<TILE>();
    let mut lane = [T::ZERO; TILE];
    for (x, y) in x4.iter().zip(y4) {
        for s in 0..TILE {
            lane[s] = lane[s] + x[s] * y[s];
        }
    }
    let mut total = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (&x, &y) in x_rest.iter().zip(y_rest) {
        total = total + x * y;
    }
    total
}

/// `to += scale from`.
pub fn add_scaled<T: Real>(scale: T, from: &[T], to: &mut [T]) {
    for (to, &v) in to.iter_mut().zip(from) {
        *to = *to + scale * v;
    }
}

/// `c = beta c`, and 0 for a `beta` of 0 whatever `c` holds.
fn scale<T: Real>(beta: T, c: &mut [T]) {
    if beta == T::ZERO {
        c.fill(T::ZERO);
    } else if beta != T::ONE {
        for v in c {
            *v = beta * *v;
        }
    }
}

/// Packs rows `i..i + m` and columns `j..j + k` of `op(a)` in groups of `TILE` rows. A group holds
/// its columns one after another, and zeros in place of missing rows.
#[allow(clippy::too_many_arguments)]
fn pack<T: Real>(
    trans: i32,
    a: &[T],
    ld: usize,
    i: usize,
    j: usize,
    m: usize,
    k: usize,
    to: &mut [T],
) {
    for (group, to) in to
        .chunks_exact_mut(TILE * k)
        .take(m.div_ceil(TILE))
        .enumerate()
    {
        let first = i + group * TILE;
        let held = (i + m - first).min(TILE);
        if held < TILE {
            to.fill(T::ZERO);
        }
        let (columns, _) = to.as_chunks_mut::<TILE>();
        if trans == NO_TRANS {
            for r in 0..held {
                let row = &a[(first + r) * ld + j..][..k];
                for (to, &v) in columns.iter_mut().zip(row) {
                    to[r] = v;
                }
            }
        } else {
            for (g, to) in columns.iter_mut().enumerate() {
                to[..held].copy_from_slice(&a[(j + g) * ld + first..][..held]);
            }
        }
    }
}

/// The product of a packed group of rows of `op(a)` with a packed group of columns of `op(b)`.
#[inline(always)]
fn tile<T: Real>(a: &[T], b: &[T]) -> [[T; TILE]; TILE] {
    let mut sum = [[T::ZERO; TILE]; TILE];
    let (a, _) = a.as_chunks::<TILE>();
    let (b, _) = b.as_chunks::<TILE>();
    for (a, b) in a.iter().zip(b) {
        for i in 0..TILE {
            for j in 0..TILE {
                sum[i][j] = sum[i][j] + a[i] * b[j];
            }
        }
    }
    sum
}

/// `c += alpha op(a) op(b)`, one row at a time, for shapes where packing costs more than it saves.
#[allow(clippy::too_many_arguments)]
fn add_by_rows<T: Real>(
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
    c: &mut [T],
    ldc: usize,
) {
    // A single column of `b` becomes a row.
    let single = tb == NO_TRANS && n == 1;
    let column: Vec<T> = if single {
        b.iter().step_by(ldb).take(k).copied().collect()
    } else {
        Vec::new()
    };
    let mut own = filled(if ta == NO_TRANS { 0 } else { k }, T::ZERO);
    for i in 0..m {
        let row = if ta == NO_TRANS {
            &a[i * lda..][..k]
        } else {
            for (g, to) in own.iter_mut().enumerate() {
                *to = a[g * lda + i];
            }
            &own[..]
        };
        let to = &mut c[i * ldc..][..n];
        if single {
            to[0] = to[0] + alpha * dot(row, &column);
        } else if tb == NO_TRANS {
            for (g, &v) in row.iter().enumerate() {
                add_scaled(alpha * v, &b[g * ldb..][..n], to);
            }
        } else {
            for (j, to) in to.iter_mut().enumerate() {
                *to = *to + alpha * dot(row, &b[j * ldb..][..k]);
            }
        }
    }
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
    if m == 0 || n == 0 {
        return;
    }
    for i in 0..m {
        scale(beta, &mut c[i * ldc..][..n]);
    }
    if k == 0 || alpha == T::ZERO {
        return;
    }
    if m <= 2 || n <= 2 || k <= 2 {
        add_by_rows(ta, tb, m, n, k, alpha, a, lda, b, ldb, c, ldc);
        return;
    }
    let deep = k.min(DEPTH);
    let mut rows = filled(m.min(ROWS).next_multiple_of(TILE) * deep, T::ZERO);
    let mut cols = filled(n.min(COLS).next_multiple_of(TILE) * deep, T::ZERO);
    // The columns of `op(b)` are the rows of its transpose.
    let turned = if tb == NO_TRANS { TRANS } else { NO_TRANS };
    for j in (0..n).step_by(COLS) {
        let wide = (n - j).min(COLS);
        for g in (0..k).step_by(DEPTH) {
            let deep = (k - g).min(DEPTH);
            pack(turned, b, ldb, j, g, wide, deep, &mut cols);
            for i in (0..m).step_by(ROWS) {
                let high = (m - i).min(ROWS);
                pack(ta, a, lda, i, g, high, deep, &mut rows);
                for (q, b) in cols
                    .chunks_exact(TILE * deep)
                    .take(wide.div_ceil(TILE))
                    .enumerate()
                {
                    let left = j + q * TILE;
                    let across = (j + wide - left).min(TILE);
                    for (r, a) in rows
                        .chunks_exact(TILE * deep)
                        .take(high.div_ceil(TILE))
                        .enumerate()
                    {
                        let top = i + r * TILE;
                        let sum = tile(a, b);
                        for (s, sum) in sum.iter().take(i + high - top).enumerate() {
                            add_scaled(alpha, sum, &mut c[(top + s) * ldc + left..][..across]);
                        }
                    }
                }
            }
        }
    }
}

/// `y = a x` for a row-major `(m, n)` matrix `a`.
pub fn times_vector(m: usize, n: usize, a: &[f64], x: &[f64], y: &mut [f64]) {
    need(a, m, n, n);
    assert!(x.len() >= n && y.len() >= m, "vector slice is too short");
    for (i, to) in y[..m].iter_mut().enumerate() {
        *to = dot(&a[i * n..][..n], &x[..n]);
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
    for i in 0..n {
        scale(beta, &mut c[i * ldc..][..=i]);
    }
    if k == 0 || alpha == T::ZERO {
        return;
    }
    let other = if trans == NO_TRANS { TRANS } else { NO_TRANS };
    let mut corner = filled(BLOCK * BLOCK, T::ZERO);
    for from in (0..n).step_by(BLOCK) {
        let wide = (n - from).min(BLOCK);
        let own = part(trans, a, lda, from, 0);
        // The square on the diagonal, of which only the lower triangle counts.
        multiply(
            trans,
            other,
            wide,
            wide,
            k,
            alpha,
            own,
            lda,
            own,
            lda,
            T::ZERO,
            &mut corner,
            BLOCK,
        );
        for i in 0..wide {
            let to = &mut c[(from + i) * ldc + from..][..=i];
            add_scaled(T::ONE, &corner[i * BLOCK..], to);
        }
        let to = from + wide;
        if to < n {
            multiply(
                trans,
                other,
                n - to,
                wide,
                k,
                alpha,
                part(trans, a, lda, to, 0),
                lda,
                own,
                lda,
                T::ONE,
                &mut c[to * ldc + from..],
                ldc,
            );
        }
    }
}

/// `c = a b` for a symmetric `(p, p)` matrix `a` and `b`, `c` with `p` rows of length `m`. Only the
/// lower triangle of `a` is read.
pub fn symmetric_product(a: &[f64], p: usize, b: &[f64], m: usize, c: &mut [f64]) {
    need(a, p, p, p);
    let mut full = filled(p * p, 0.0);
    for i in 0..p {
        for j in 0..=i {
            full[i * p + j] = a[i * p + j];
            full[j * p + i] = a[i * p + j];
        }
    }
    multiply(NO_TRANS, NO_TRANS, p, m, p, 1.0, &full, p, b, m, 0.0, c, m);
}

/// Replaces the lower triangle of the row-major `(p, p)` matrix `a` by its Cholesky factor. False
/// when `a` is not positive definite.
pub fn cholesky<T: Real>(a: &mut [T], p: usize) -> bool {
    need(a, p, p, p);
    let mut panel = Vec::new();
    for from in (0..p).step_by(BLOCK) {
        let to = (from + BLOCK).min(p);
        let wide = to - from;
        for i in from..p {
            let (above, own) = a.split_at_mut(i * p);
            for j in from..to.min(i + 1) {
                if j == i {
                    let t = own[i] - dot(&own[from..i], &own[from..i]);
                    if t.is_nan() || t <= T::ZERO {
                        return false;
                    }
                    own[i] = t.sqrt();
                } else {
                    let other = &above[j * p..][..=j];
                    own[j] = (own[j] - dot(&own[from..j], &other[from..j])) / other[j];
                }
            }
        }
        if to < p {
            panel.clear();
            for i in to..p {
                panel.extend_from_slice(&a[i * p + from..i * p + to]);
            }
            let rest = &mut a[to * p + to..];
            gram(
                NO_TRANS,
                p - to,
                wide,
                -T::ONE,
                &panel,
                wide,
                T::ONE,
                rest,
                p,
            );
        }
    }
    true
}

/// `b = op(a)^-1 b` for a triangular `(p, p)` matrix `a` and `(p, m)` right-hand sides `b`.
pub fn solve<T: Real>(uplo: i32, trans: i32, a: &[T], p: usize, b: &mut [T], m: usize) {
    need(a, p, p, p);
    need(b, p, m, m);
    if m == 0 {
        return;
    }
    let entry = |i: usize, j: usize| {
        if trans == NO_TRANS {
            a[i * p + j]
        } else {
            a[j * p + i]
        }
    };
    let forward = (uplo == LOWER) == (trans == NO_TRANS);
    let blocks = p.div_ceil(BLOCK);
    for step in 0..blocks {
        let block = if forward { step } else { blocks - 1 - step };
        let from = block * BLOCK;
        let to = (from + BLOCK).min(p);
        for s in 0..to - from {
            let i = if forward { from + s } else { to - 1 - s };
            let (above, rest) = b.split_at_mut(i * m);
            let (own, below) = rest.split_at_mut(m);
            if forward {
                for j in from..i {
                    add_scaled(-entry(i, j), &above[j * m..][..m], own);
                }
            } else {
                for j in i + 1..to {
                    add_scaled(-entry(i, j), &below[(j - i - 1) * m..][..m], own);
                }
            }
            let pivot = entry(i, i);
            for v in own {
                *v = *v / pivot;
            }
        }
        // Takes the solved rows off the ones still to solve.
        let (rows, solved, open, first) = if forward {
            let (done, open) = b.split_at_mut(to * m);
            (p - to, &done[from * m..], open, to)
        } else {
            let (open, done) = b.split_at_mut(from * m);
            (from, &done[..(to - from) * m], open, 0)
        };
        if rows > 0 {
            multiply(
                trans,
                NO_TRANS,
                rows,
                m,
                to - from,
                -T::ONE,
                part(trans, a, p, first, from),
                p,
                solved,
                m,
                T::ONE,
                open,
                m,
            );
        }
    }
}

/// `r = l' r` for a lower triangular `l` and an upper triangular `r`, both `(p, p)`.
pub fn lift<T: Real>(l: &[T], r: &mut [T], p: usize) {
    need(l, p, p, p);
    need(r, p, p, p);
    // A row of the result only needs itself and the rows below, so the order from the top is safe.
    for from in (0..p).step_by(BLOCK) {
        let to = (from + BLOCK).min(p);
        for i in from..to {
            let (own, below) = r[i * p..].split_at_mut(p);
            for v in own.iter_mut() {
                *v = l[i * p + i] * *v;
            }
            for j in i + 1..to {
                add_scaled(l[j * p + i], &below[(j - i - 1) * p..][..p], own);
            }
        }
        if to < p {
            let (own, below) = r.split_at_mut(to * p);
            multiply(
                TRANS,
                NO_TRANS,
                to - from,
                p,
                p - to,
                T::ONE,
                &l[to * p + from..],
                p,
                below,
                p,
                T::ONE,
                &mut own[from * p..],
                p,
            );
        }
    }
}

/// The reflection `1 - tau v v'` with `v[0] = 1` that turns `x` into `(beta, 0, ...)`. Writes `beta`
/// and the rest of `v` to `x` and returns `tau`, which is 0 when `x` has that form already.
fn reflection<T: Real>(x: &mut [T]) -> T {
    let Some((head, rest)) = x.split_first_mut() else {
        return T::ZERO;
    };
    let most = rest.iter().fold(T::ZERO, |m, v| m.max_nan(v.abs()));
    if most == T::ZERO {
        return T::ZERO;
    }
    // Scaled, so that no square overflows or vanishes.
    let most = most.max_nan(head.abs());
    let mut square = (*head / most) * (*head / most);
    for &v in rest.iter() {
        square = square + (v / most) * (v / most);
    }
    let size = most * square.sqrt();
    let beta = if *head > T::ZERO { -size } else { size };
    let tau = (beta - *head) / beta;
    let down = *head - beta;
    for v in rest {
        *v = *v / down;
    }
    *head = beta;
    tau
}

/// Applies the reflection of `v`, whose first number counts as 1, to `x`.
fn reflect<T: Real>(v: &[T], tau: T, x: &mut [T]) {
    if tau == T::ZERO {
        return;
    }
    let t = tau * (x[0] + dot(&v[1..], &x[1..]));
    x[0] = x[0] - t;
    add_scaled(-t, &v[1..], &mut x[1..]);
}

/// Eigenvalues in ascending order and eigenvectors, in the rows of `a`, of a symmetric `(p, p)`
/// matrix `a`, of which only the lower triangle is read. False when the search does not end.
///
/// Reflections bring `a` to a tridiagonal form, and QR steps with a shift make it diagonal.
pub fn eigen(a: &mut [f64], p: usize, w: &mut [f64], _work: &mut [f64]) -> bool {
    need(a, p, p, p);
    assert!(w.len() >= p, "eigenvalue slice is too short");
    if p == 0 {
        return true;
    }
    let most = (0..p)
        .flat_map(|i| &a[i * p..=i * p + i])
        .fold(0.0f64, |m, v| m.max_nan(v.abs()));
    if !most.is_finite() {
        return false;
    }
    let unit = if most > 0.0 { most } else { 1.0 };
    let mut full = filled(p * p, 0.0);
    for i in 0..p {
        for j in 0..=i {
            full[i * p + j] = a[i * p + j] / unit;
            full[j * p + i] = full[i * p + j];
        }
    }
    let mut off = filled(p, 0.0);
    let mut taus = filled(p, 0.0);
    let mut along = filled(p, 0.0);
    // Row `k` from column `k + 1` on keeps the vector of its reflection.
    for k in 0..p.saturating_sub(1) {
        let (above, below) = full.split_at_mut((k + 1) * p);
        let v = &mut above[k * p + k + 1..];
        let tau = reflection(v);
        off[k] = v[0];
        taus[k] = tau;
        if tau == 0.0 {
            continue;
        }
        v[0] = 1.0;
        let n = v.len();
        let along = &mut along[..n];
        for (i, to) in along.iter_mut().enumerate() {
            *to = tau * dot(v, &below[i * p + k + 1..][..n]);
        }
        let half = 0.5 * tau * dot(v, along);
        add_scaled(-half, v, along);
        for i in 0..n {
            let row = &mut below[i * p + k + 1..][..n];
            add_scaled(-v[i], along, row);
            add_scaled(-along[i], v, row);
        }
    }
    for i in 0..p {
        w[i] = full[i * p + i];
    }
    // The rows of `a` become the columns of the product of all reflections.
    a[..p * p].fill(0.0);
    for i in 0..p {
        a[i * p + i] = 1.0;
    }
    for k in (0..p.saturating_sub(1)).rev() {
        let v = &full[k * p + k + 1..(k + 1) * p];
        for row in a[..p * p].chunks_exact_mut(p).skip(k + 1) {
            reflect(v, taus[k], &mut row[k + 1..]);
        }
    }
    if !diagonalize(&mut w[..p], &mut off, a, p) {
        return false;
    }
    for i in 0..p {
        let least = (i..p).fold(i, |m, j| if w[j] < w[m] { j } else { m });
        if least != i {
            w.swap(i, least);
            let (above, below) = a.split_at_mut(least * p);
            above[i * p..][..p].swap_with_slice(&mut below[..p]);
        }
    }
    for v in &mut w[..p] {
        *v *= unit;
    }
    true
}

/// Turns the tridiagonal matrix with the diagonal `w` and `off` beside it into its eigenvalues, and
/// the rows of `a` with it, by implicit QL steps.
fn diagonalize(w: &mut [f64], off: &mut [f64], a: &mut [f64], p: usize) -> bool {
    for l in 0..p {
        let mut steps = 0;
        loop {
            let end = (l..p - 1)
                .find(|&m| off[m].abs() <= f64::EPSILON * (w[m].abs() + w[m + 1].abs()))
                .unwrap_or(p - 1);
            if end == l {
                break;
            }
            steps += 1;
            if steps > ROTATIONS {
                return false;
            }
            let half = (w[l + 1] - w[l]) / (2.0 * off[l]);
            let long = half.hypot(1.0);
            let mut g = w[end] - w[l] + off[l] / (half + long.copysign(half));
            let (mut sin, mut cos, mut shift) = (1.0, 1.0, 0.0);
            let mut split = false;
            for i in (l..end).rev() {
                let f = sin * off[i];
                let b = cos * off[i];
                let size = f.hypot(g);
                off[i + 1] = size;
                if size == 0.0 {
                    // The matrix falls into two parts here.
                    w[i + 1] -= shift;
                    off[end] = 0.0;
                    split = true;
                    break;
                }
                sin = f / size;
                cos = g / size;
                g = w[i + 1] - shift;
                let turn = (w[i] - g) * sin + 2.0 * cos * b;
                shift = sin * turn;
                w[i + 1] = g + shift;
                g = cos * turn - b;
                let (one, two) = a[i * p..(i + 2) * p].split_at_mut(p);
                for (x, y) in one.iter_mut().zip(two) {
                    let (u, v) = (*x, *y);
                    *y = sin * u + cos * v;
                    *x = cos * u - sin * v;
                }
            }
            if !split {
                w[l] -= shift;
                off[l] = g;
                off[end] = 0.0;
            }
        }
    }
    true
}

/// Replaces the `p` columns of length `n` in the rows of `a`, `(p, n)`, by their QR factorization.
pub fn householder<T: Real>(a: &mut [T], p: usize, n: usize, tau: &mut [T]) -> bool {
    need(a, p, n, n);
    assert!(tau.len() >= p, "QR scale slice is too short");
    for k in 0..p.min(n) {
        let (own, below) = a[k * n..p * n].split_at_mut(n);
        tau[k] = reflection(&mut own[k..]);
        for x in below.chunks_exact_mut(n) {
            reflect(&own[k..], tau[k], &mut x[k..]);
        }
    }
    true
}

/// `b = Q' b` for the `m` columns in the rows of `b`, `(m, n)`, and the `Q` of [`householder`].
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
    if p > n {
        return false;
    }
    for x in b.chunks_exact_mut(n.max(1)).take(m) {
        for k in 0..p {
            reflect(&a[k * n + k..(k + 1) * n], tau[k], &mut x[k..]);
        }
    }
    true
}

/// Replaces the result of [`householder`] by the first `p` columns of `Q`, in the rows of `a`.
pub fn form_householder<T: Real>(a: &mut [T], p: usize, n: usize, tau: &[T]) -> bool {
    need(a, p, n, n);
    assert!(tau.len() >= p, "QR scale slice is too short");
    if p > n {
        return false;
    }
    let vectors = copied(&a[..p * n]);
    a[..p * n].fill(T::ZERO);
    for j in 0..p {
        let x = &mut a[j * n..][..n];
        x[j] = T::ONE;
        for k in (0..=j).rev() {
            reflect(&vectors[k * n + k..(k + 1) * n], tau[k], &mut x[k..]);
        }
    }
    true
}

/// The same calls to this module and to the BLAS and LAPACK of the platform.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::blas;

    const SIZES: [usize; 7] = [1, 2, 3, 7, 32, 33, 70];

    /// Numbers between -1 and 1 that depend on `seed`.
    fn numbers<T: Real>(len: usize, seed: u64) -> Vec<T> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let next = |_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            T::f((state >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
        };
        (0..len).map(next).collect()
    }

    fn agree<T: Real>(own: &[T], platform: &[T], what: &str) {
        let limit = 1e4 * T::EPSILON.to_f64();
        let most = platform.iter().fold(1.0f64, |m, v| m.max(v.abs().to_f64()));
        assert_eq!(own.len(), platform.len());
        for (i, (a, b)) in own.iter().zip(platform).enumerate() {
            let gap = (a.to_f64() - b.to_f64()).abs();
            assert!(gap <= limit * most, "{what} at {i}: {gap:e}");
        }
    }

    /// A triangular matrix that is easy to invert. The other triangle holds numbers nobody may read.
    fn triangle<T: Real>(p: usize) -> Vec<T> {
        let mut a = numbers::<T>(p * p, 3);
        for v in &mut a {
            *v = *v / T::usz(p);
        }
        for i in 0..p {
            a[i * p + i] = T::f(1.5) + a[i * p + i];
        }
        a
    }

    fn check_products<T: Real>() {
        for (m, n, k) in [
            (1, 1, 1),
            (5, 1, 9),
            (1, 6, 9),
            (3, 7, 2),
            (4, 4, 4),
            (9, 13, 300),
            (70, 1030, 5),
            (67, 6, 31),
        ] {
            for ta in [NO_TRANS, TRANS] {
                for tb in [NO_TRANS, TRANS] {
                    for (alpha, beta) in [(1.0, 0.0), (-2.0, 1.0), (0.5, -0.3)] {
                        let (lda, ldb) = (
                            if ta == NO_TRANS { k } else { m } + 2,
                            if tb == NO_TRANS { n } else { k } + 1,
                        );
                        let a = numbers::<T>(m.max(k) * lda, 1);
                        let b = numbers::<T>(n.max(k) * ldb, 2);
                        let mut own = numbers::<T>(m * (n + 3), 4);
                        let mut platform = own.clone();
                        let (alpha, beta) = (T::f(alpha), T::f(beta));
                        multiply(
                            ta,
                            tb,
                            m,
                            n,
                            k,
                            alpha,
                            &a,
                            lda,
                            &b,
                            ldb,
                            beta,
                            &mut own,
                            n + 3,
                        );
                        blas::multiply(
                            ta,
                            tb,
                            m,
                            n,
                            k,
                            alpha,
                            &a,
                            lda,
                            &b,
                            ldb,
                            beta,
                            &mut platform,
                            n + 3,
                        );
                        agree(&own, &platform, "multiply");
                    }
                }
            }
        }
        for n in SIZES {
            for trans in [NO_TRANS, TRANS] {
                let k = 45;
                let lda = if trans == NO_TRANS { k } else { n };
                let a = numbers::<T>(n * k, 5);
                let mut own = numbers::<T>(n * n, 6);
                let mut platform = own.clone();
                let (alpha, beta) = (T::f(-1.5), T::f(0.5));
                gram(trans, n, k, alpha, &a, lda, beta, &mut own, n);
                blas::gram(trans, n, k, alpha, &a, lda, beta, &mut platform, n);
                agree(&own, &platform, "gram");
            }
        }
    }

    fn check_triangles<T: Real>() {
        for p in SIZES {
            let a = triangle::<T>(p);
            for m in [1, 5, 40] {
                for uplo in [LOWER, UPPER] {
                    for trans in [NO_TRANS, TRANS] {
                        let mut own = numbers::<T>(p * m, 7);
                        let mut platform = own.clone();
                        solve(uplo, trans, &a, p, &mut own, m);
                        blas::solve(uplo, trans, &a, p, &mut platform, m);
                        agree(&own, &platform, "solve");
                    }
                }
            }
            let mut own = numbers::<T>(p * p, 8);
            let mut platform = own.clone();
            lift(&a, &mut own, p);
            blas::lift(&a, &mut platform, p);
            agree(&own, &platform, "lift");

            let mut own = filled(p * p, T::ZERO);
            gram(NO_TRANS, p, p, T::ONE, &a, p, T::ZERO, &mut own, p);
            let mut platform = own.clone();
            assert!(cholesky(&mut own, p));
            assert!(blas::cholesky(&mut platform, p));
            agree(&own, &platform, "cholesky");
            for bad in [-T::ONE, T::NAN] {
                let mut own = platform.clone();
                own[p * p - 1] = bad;
                assert!(!cholesky(&mut own, p));
            }
        }
    }

    fn check_reflections<T: Real>() {
        for (p, n) in [(1, 1), (1, 5), (4, 4), (6, 50), (40, 90)] {
            let m = 3;
            let mut own = numbers::<T>(p * n, 9);
            // A column that has its form already.
            own[1..n].fill(T::ZERO);
            let mut platform = own.clone();
            let (mut tau, mut other) = (filled(p, T::ZERO), filled(p, T::ZERO));
            assert!(householder(&mut own, p, n, &mut tau));
            assert!(blas::householder(&mut platform, p, n, &mut other));
            agree(&own, &platform, "householder");
            agree(&tau, &other, "tau");
            let mut b = numbers::<T>(m * n, 10);
            let mut c = b.clone();
            assert!(apply_householder(&own, p, n, &tau, &mut b, m));
            assert!(blas::apply_householder(&own, p, n, &tau, &mut c, m));
            agree(&b, &c, "apply_householder");
            assert!(form_householder(&mut own, p, n, &tau));
            assert!(blas::form_householder(&mut platform, p, n, &other));
            agree(&own, &platform, "form_householder");
        }
    }

    #[test]
    fn products_match_the_platform() {
        check_products::<f64>();
        check_products::<f32>();
        for p in SIZES {
            let (a, b) = (numbers::<f64>(p * p, 11), numbers::<f64>(p * 9, 12));
            let (mut own, mut platform) = (filled(p * 9, 0.0), filled(p * 9, 0.0));
            symmetric_product(&a, p, &b, 9, &mut own);
            blas::symmetric_product(&a, p, &b, 9, &mut platform);
            agree(&own, &platform, "symmetric_product");
            times_vector(p, p, &a, &b, &mut own);
            blas::times_vector(p, p, &a, &b, &mut platform);
            agree(&own, &platform, "times_vector");
        }
    }

    #[test]
    fn triangles_match_the_platform() {
        check_triangles::<f64>();
        check_triangles::<f32>();
    }

    #[test]
    fn reflections_match_the_platform() {
        check_reflections::<f64>();
        check_reflections::<f32>();
    }

    #[test]
    fn eigenvalues_match_the_platform() {
        for p in SIZES {
            for scale in [1.0, 1e-200, 1e200] {
                let a: Vec<f64> = numbers::<f64>(p * p, 13)
                    .iter()
                    .map(|v| v * scale)
                    .collect();
                let (mut own, mut platform) = (a.clone(), a.clone());
                let (mut w, mut other) = (filled(p, 0.0), filled(p, 0.0));
                let mut work = filled(34 * p, 0.0);
                assert!(eigen(&mut own, p, &mut w, &mut work));
                assert!(blas::eigen(&mut platform, p, &mut other, &mut work));
                let down = |x: &[f64]| x.iter().map(|v| v / scale).collect::<Vec<_>>();
                agree(&down(&w), &down(&other), "eigenvalues");
                // An eigenvector may have either sign.
                for (x, y) in own.chunks_exact(p).zip(platform.chunks_exact(p)) {
                    assert!((dot(x, y).abs() - 1.0).abs() < 1e-8, "eigenvector");
                }
            }
        }
        // Equal eigenvalues, and a matrix that is diagonal already.
        let mut same = filled(25, 0.0);
        for i in 0..5 {
            same[i * 6] = if i == 2 { -3.0 } else { 2.0 };
        }
        let mut w = [0.0; 5];
        assert!(eigen(&mut same, 5, &mut w, &mut []));
        agree(&w, &[-3.0, 2.0, 2.0, 2.0, 2.0], "eigenvalues");
        assert!(!eigen(&mut [f64::NAN], 1, &mut [0.0], &mut []));
    }
}
