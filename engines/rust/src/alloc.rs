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
