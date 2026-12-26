//! Fallible allocations for user-sized buffers.

/// Returns a vector of `len` copies of `value`.
///
/// A failed or overflowing reservation panics, which the FFI guard catches and reports as a trap,
/// instead of aborting the Python process.
pub fn filled<T: Clone>(len: usize, value: T) -> Vec<T> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        panic!("allocation of {len} elements failed");
    }
    out.resize(len, value);
    out
}

/// Returns a copy of `src` using a fallible reservation.
pub fn copied<T: Copy>(src: &[T]) -> Vec<T> {
    let mut out = Vec::new();
    if out.try_reserve_exact(src.len()).is_err() {
        panic!("allocation of {} elements failed", src.len());
    }
    out.extend_from_slice(src);
    out
}

/// Returns `0..len` as `i32`.
pub fn i32_indexes(len: usize) -> Vec<i32> {
    let mut out = filled(len, 0i32);
    for (i, value) in out.iter_mut().enumerate() {
        *value = i as i32;
    }
    out
}
