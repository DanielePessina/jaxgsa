//! Short vectors as arrays, in loops that the compiler turns into SIMD instructions.

use crate::real::Real;

/// Some numbers that move and calculate together.
pub trait Vector<T>: Copy {
    fn splat(v: T) -> Self;
    /// The first numbers of `x`.
    fn load(x: &[T]) -> Self;
    /// Writes to the first places of `to`.
    fn store(self, to: &mut [T]);
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn abs(self) -> Self;
    fn sum(self) -> T;
}

impl<T: Real, const N: usize> Vector<T> for [T; N] {
    #[inline(always)]
    fn splat(v: T) -> Self {
        [v; N]
    }

    #[inline(always)]
    fn load(x: &[T]) -> Self {
        let x = &x[..N];
        std::array::from_fn(|k| x[k])
    }

    #[inline(always)]
    fn store(self, to: &mut [T]) {
        to[..N].copy_from_slice(&self);
    }

    #[inline(always)]
    fn add(self, o: Self) -> Self {
        std::array::from_fn(|k| self[k] + o[k])
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        std::array::from_fn(|k| self[k] - o[k])
    }

    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        std::array::from_fn(|k| self[k] * o[k])
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.map(T::abs)
    }

    /// Adds the halves until one number is left, so `N` must be a power of two.
    #[inline(always)]
    fn sum(mut self) -> T {
        let mut w = N;
        while w > 1 {
            w /= 2;
            for k in 0..w {
                self[k] = self[k] + self[k + w];
            }
        }
        self[0]
    }
}
