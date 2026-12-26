//! Sorting rows by a value.

/// The values of `x` with their places, in ascending order. NaN comes last, and equal values, also
/// NaN or zeros of either sign, keep the order of their places.
pub fn sorted_places(x: impl ExactSizeIterator<Item = f64>) -> Vec<(f64, usize)> {
    let mut pairs = crate::alloc::collected(x.enumerate().map(|(i, v)| (v, i)));
    // The place breaks every tie, so an unstable sort gives the same order.
    pairs.sort_unstable_by(|(u, i), (v, j)| {
        u.partial_cmp(v)
            .unwrap_or_else(|| u.is_nan().cmp(&v.is_nan()))
            .then(i.cmp(j))
    });
    pairs
}
