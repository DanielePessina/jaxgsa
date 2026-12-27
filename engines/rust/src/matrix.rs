//! What `blas.rs` and `dense.rs` share: the names of the matrix options and the size check.

pub const NO_TRANS: i32 = 111;
pub const TRANS: i32 = 112;
pub const UPPER: i32 = 121;
pub const LOWER: i32 = 122;

/// Asserts that a row-major matrix of `rows` rows and `cols` columns with leading dimension `ld`
/// fits its slice.
pub fn need<T>(slice: &[T], rows: usize, cols: usize, ld: usize) {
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
