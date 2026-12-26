//! Fallible allocations for buffers whose length depends on the data. Without memory, `vec!`,
//! `collect` and `push` abort the Python process. The functions here only end the kernel.

/// What a failed allocation unwinds with. The FFI guard reports it as a code of its own.
pub struct OutOfMemory;

/// Returns an empty vector with room for `len` values.
pub fn with_capacity<T>(len: usize) -> Vec<T> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        // Unlike a panic, this prints nothing.
        std::panic::resume_unwind(Box::new(OutOfMemory));
    }
    out
}

/// Returns a vector of `len` copies of `value`.
pub fn filled<T: Clone>(len: usize, value: T) -> Vec<T> {
    let mut out = with_capacity(len);
    out.resize(len, value);
    out
}

/// Returns a copy of `src`.
pub fn copied<T: Copy>(src: &[T]) -> Vec<T> {
    let mut out = with_capacity(src.len());
    out.extend_from_slice(src);
    out
}

/// Returns the values of an iterator of known length.
pub fn collected<T>(values: impl ExactSizeIterator<Item = T>) -> Vec<T> {
    let mut out = with_capacity(values.len());
    out.extend(values);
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
