//! Parallel loops. Native builds spread them over the cores with rayon; the browser runs them on
//! the calling thread.

#[cfg(not(target_arch = "wasm32"))]
pub fn for_each_chunk<T: Send>(
    out: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    use rayon::prelude::*;
    out.par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(t, part)| f(t, part));
}

#[cfg(target_arch = "wasm32")]
pub fn for_each_chunk<T>(out: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T])) {
    for (t, part) in out.chunks_mut(chunk).enumerate() {
        f(t, part);
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn map<T: Send + Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Send + Sync) -> Vec<R> {
    use rayon::prelude::*;
    items.par_iter().map(f).collect()
}

#[cfg(target_arch = "wasm32")]
pub fn map<T, R>(items: &[T], f: impl Fn(&T) -> R) -> Vec<R> {
    items.iter().map(f).collect()
}
