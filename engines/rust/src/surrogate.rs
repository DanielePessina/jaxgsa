//! The polynomial chaos fit of the studio: the Sobol indices, the Shapley effects and the fit
//! quality of the outputs of one design. The coefficients minimise
//! `|Phi c - y|^2 + ridge |c|^2`, as in jaxgsa.
//!
//! The Gram matrix `Phi' Phi` alone loses the digits of a design with nearly dependent terms. So its
//! Cholesky factor `L1` only changes the basis: the rows of `L1^-1 Phi'` are nearly orthonormal, and
//! the fit uses their Gram matrix, `inner`. The ridge is then `ridge K`, with `K = L1^-1 L1^-T`.
//!
//! `Phi` is not stored. Each pass builds it in blocks of rows.

use crate::alloc::filled;
use crate::blas::{self, add_scaled, dot, gram, LOWER, NO_TRANS, TRANS};
use crate::rows::{sum_of, sum_squares};

const ROWS: usize = 128;
/// Keeps `1 - leverage` away from zero for a row that the fit meets exactly.
const LEVERAGE_CLIP: f64 = 1e-10;
/// The default ridge at a pivot share of 1e-20. It falls to EPSILON at a share `BAND` times larger.
const LOW_RIDGE: f64 = 3e-9;
const BAND: f64 = 1e4;
/// Above this pivot share the Gram matrix keeps enough digits, and the default ridge moves no index
/// by more than about 1e-9.
const CLEAR: f64 = 1e-4;
/// Above this pivot share the Gram matrix of a resample gives about 8 digits.
const ENOUGH: f64 = 1e-7;
/// An ST that moves by more than this with twice the ridge is unreliable.
const MOVED: f64 = 1e-3;
/// Numbers per output in [`surrogate`] after the indices.
const QUALITY: usize = 5;

/// The inputs and the terms of a fit.
#[derive(Clone, Copy)]
pub struct Terms<'a> {
    /// The inputs on the reference domain, `(n, d)`.
    pub x: &'a [f64],
    /// 1 for a normal input, else 0 for a uniform one.
    pub hermite: &'a [i32],
    /// The degree of each input in each term, `(terms, d)`. Term 0 is the constant.
    pub index: &'a [i32],
    pub degree: usize,
}

impl Terms<'_> {
    fn d(&self) -> usize {
        self.hermite.len()
    }

    fn n(&self) -> usize {
        self.x.len() / self.d()
    }

    fn terms(&self) -> usize {
        self.index.len() / self.d()
    }

    /// Whether the sizes fit each other and `y`, `(m, n)`, and every degree is known.
    fn fits(&self, y: &[f64]) -> bool {
        let d = self.d();
        d > 0
            && !self.x.is_empty()
            && self.x.len().is_multiple_of(d)
            && !y.is_empty()
            && y.len().is_multiple_of(self.n())
            && !self.index.is_empty()
            && self.index.len().is_multiple_of(d)
            && self
                .index
                .iter()
                .all(|&v| usize::try_from(v).is_ok_and(|v| v <= self.degree))
    }

    /// Fills `table`, `(d, degree + 1, k)`, with the orthonormal polynomials of the rows from `from`.
    fn polynomials(&self, from: usize, k: usize, table: &mut [f64]) {
        let d = self.d();
        for (j, table) in table
            .chunks_exact_mut((self.degree + 1) * k)
            .take(d)
            .enumerate()
        {
            let hermite = self.hermite[j] != 0;
            table[..k].fill(1.0);
            if self.degree > 0 {
                for (s, to) in table[k..2 * k].iter_mut().enumerate() {
                    *to = self.x[(from + s) * d + j];
                }
            }
            for n in 1..self.degree {
                let m = n as f64;
                let (known, next) = table.split_at_mut((n + 1) * k);
                let (x, one, two) = (&known[k..2 * k], &known[n * k..], &known[(n - 1) * k..]);
                for (s, to) in next[..k].iter_mut().enumerate() {
                    *to = if hermite {
                        x[s] * one[s] - m * two[s]
                    } else {
                        ((2.0 * m + 1.0) * x[s] * one[s] - m * two[s]) / (m + 1.0)
                    };
                }
            }
            let mut factorial = 1.0;
            for (n, row) in table.chunks_exact_mut(k).enumerate().skip(1) {
                factorial *= n as f64;
                let scale = if hermite {
                    1.0 / f64::sqrt(factorial)
                } else {
                    (2.0 * n as f64 + 1.0).sqrt()
                };
                for v in row {
                    *v *= scale;
                }
            }
        }
    }

    /// Fills `phi`, `(terms, k)`, for the `k` rows from `from`.
    fn design(&self, from: usize, k: usize, table: &mut [f64], phi: &mut [f64]) {
        self.polynomials(from, k, table);
        let terms = self.index.chunks_exact(self.d());
        for (own, degrees) in phi.chunks_exact_mut(k).zip(terms) {
            own.fill(1.0);
            for (j, &n) in degrees.iter().enumerate() {
                if n > 0 {
                    let at = (j * (self.degree + 1) + n as usize) * k;
                    for (to, v) in own.iter_mut().zip(&table[at..at + k]) {
                        *to *= v;
                    }
                }
            }
        }
    }

    /// Writes S1, ST and the Shapley effects, each of length `d`. Each term gives its share of the
    /// variance to its input alone (S1), to each of its inputs (ST), or in equal parts to them
    /// (Shapley).
    fn shares(&self, c: &[f64], constant: bool, out: &mut [f64]) {
        let d = self.d();
        let mut total = 0.0;
        out.fill(0.0);
        for (c, degrees) in c.iter().zip(self.index.chunks_exact(d)).skip(1) {
            let part = c * c;
            total += part;
            let held = degrees.iter().filter(|&&n| n > 0).count();
            for (j, _) in degrees.iter().enumerate().filter(|(_, &n)| n > 0) {
                if held == 1 {
                    out[j] += part;
                }
                out[d + j] += part;
                out[2 * d + j] += part / held as f64;
            }
        }
        // A total that is infinite, or below the normal numbers, has lost its digits.
        let usable = !constant && (f64::MIN_POSITIVE..f64::INFINITY).contains(&total);
        for v in out {
            *v = if usable { *v / total } else { f64::NAN };
        }
    }
}

/// The ridge that jaxgsa takes by default, over the mean diagonal of the Gram matrix. `share` is the
/// smallest part of a term that the terms before it leave unexplained.
fn default_ridge(share: f64) -> f64 {
    let t = share.max(1e-300);
    if t <= 1e-20 {
        return (30.0 * t.sqrt()).max(1e-12);
    }
    let part = ((t / 1e-20).ln() / BAND.ln()).min(1.0);
    let (low, high) = (LOW_RIDGE.ln(), f64::EPSILON.ln());
    (low + part * (high - low)).exp()
}

/// Whether `a` has a Cholesky factor of finite numbers, which replaces its lower triangle.
fn cholesky(a: &mut [f64], p: usize) -> bool {
    blas::cholesky(a, p) && (0..p).all(|t| a[t * p + t].is_finite())
}

fn solve_lower(l: &[f64], p: usize, x: &mut [f64], k: usize) {
    blas::solve(LOWER, NO_TRANS, l, p, x, k);
}

fn solve_upper(l: &[f64], x: &mut [f64]) {
    blas::solve(LOWER, TRANS, l, x.len(), x, 1);
}

/// The identity matrix.
fn identity(p: usize) -> Vec<f64> {
    let mut a = filled(p * p, 0.0);
    for t in 0..p {
        a[t * p + t] = 1.0;
    }
    a
}

/// A solved fit: the factor, and the coefficients in the basis of `L1`, `(m, p)`.
struct Solved {
    l: Vec<f64>,
    z: Vec<f64>,
}

/// Everything of a sample that its fit needs. `b`, `(m, p)`, is the right-hand side of the outputs
/// after `mean` was taken off, and `square` the squared length of each term.
struct Sample<'a> {
    p: usize,
    l1: &'a [f64],
    k: &'a [f64],
    inner: &'a [f64],
    square: &'a [f64],
    b: &'a [f64],
    mean: &'a [f64],
}

impl Sample<'_> {
    /// The factor and the coefficients with this ridge, or None when the factorization fails. The
    /// ridge also acts on the mean that was taken off.
    fn solve(&self, ridge: f64) -> Option<Solved> {
        let p = self.p;
        let mut l = filled(p * p, 0.0);
        for i in 0..p {
            for j in i * p..=i * p + i {
                l[j] = self.inner[j] + ridge * self.k[j];
            }
        }
        if !cholesky(&mut l, p) {
            return None;
        }
        let mut first = filled(p, 0.0);
        first[0] = 1.0;
        solve_lower(self.l1, p, &mut first, 1);
        let mut z = filled(self.b.len(), 0.0);
        for ((z, b), mean) in z
            .chunks_exact_mut(p)
            .zip(self.b.chunks_exact(p))
            .zip(self.mean)
        {
            for t in 0..p {
                z[t] = b[t] - mean * ridge * first[t];
            }
            solve_lower(&l, p, z, 1);
            solve_upper(&l, z);
        }
        Some(Solved { l, z })
    }

    /// The smallest part of a term that the terms before it leave unexplained, from the factor
    /// `L1 l`.
    fn pivot_share(&self, l: &[f64], ridge: f64) -> f64 {
        let mut least = f64::INFINITY;
        for t in 0..self.p {
            let at = t * self.p + t;
            let pivot = self.l1[at] * l[at];
            let length = self.square[t] + ridge;
            least = least.min(if length > 0.0 {
                pivot * pivot / length
            } else {
                0.0
            });
        }
        least
    }

    /// The ridge of a fit, the share its rank check reads, and the fit without the default ridge.
    /// `ridge` is NaN for the default.
    fn choose_ridge(&self, ridge: f64) -> (f64, f64, Option<Solved>) {
        let given = if ridge.is_nan() { 0.0 } else { ridge };
        let plain = self.solve(given);
        // A factorization that fails has a term with nothing left.
        let share = plain
            .as_ref()
            .map_or(0.0, |fit| self.pivot_share(&fit.l, given));
        let used = if ridge.is_nan() {
            default_ridge(share) * sum_of(self.square) / self.p as f64
        } else {
            ridge
        };
        (used, share, plain)
    }

    /// Writes the indices of output `q` to `out`, `(3 d)`, and returns how far ST moves from `fit`
    /// to `twice`, the fit with twice the ridge.
    fn indices(
        &self,
        g: &Terms,
        fit: &Solved,
        twice: Option<&Solved>,
        q: usize,
        constant: bool,
        out: &mut [f64],
    ) -> f64 {
        let (p, d) = (self.p, g.d());
        let mut c = fit.z[q * p..(q + 1) * p].to_vec();
        solve_upper(self.l1, &mut c);
        g.shares(&c, constant, out);
        let Some(twice) = twice.filter(|_| !constant) else {
            return 0.0;
        };
        let mut other = filled(3 * d, 0.0);
        c.copy_from_slice(&twice.z[q * p..(q + 1) * p]);
        solve_upper(self.l1, &mut c);
        g.shares(&c, false, &mut other);
        (d..2 * d).fold(0.0, |most, j| most.max((other[j] - out[j]).abs()))
    }
}

/// Adds `phi (y - mean)` for the `k` rows from `from` on to `b`, `(m, p)`.
fn add_right(phi: &[f64], y: &[f64], mean: &[f64], from: usize, k: usize, b: &mut [f64]) {
    let (m, n) = (mean.len(), y.len() / mean.len());
    let p = b.len() / m;
    let mut part = [0.0; ROWS];
    for (q, b) in b.chunks_exact_mut(p).enumerate() {
        for (to, v) in part.iter_mut().zip(&y[q * n + from..][..k]) {
            *to = v - mean[q];
        }
        for (to, phi) in b.iter_mut().zip(phi.chunks_exact(k)) {
            *to += dot(phi, &part[..k]);
        }
    }
}

/// `1 - leverage` of the `k` rows in `phi`, `(p, k)`, for the fit with factor `l`.
fn margins(l: &[f64], phi: &[f64], p: usize, k: usize, turned: &mut [f64], left: &mut [f64]) {
    let turned = &mut turned[..p * k];
    turned.copy_from_slice(phi);
    solve_lower(l, p, turned, k);
    left.fill(1.0);
    for row in turned.chunks_exact(k) {
        for (left, v) in left.iter_mut().zip(row) {
            *left -= v * v;
        }
    }
}

/// Fits the outputs `y`, `(m, n)`, which share one factorization. `ridge` is NaN for the default of
/// jaxgsa.
///
/// `out` receives per output S1, ST and the Shapley effects, each of length `d`, then the explained
/// variance, the leave-one-out error, the standard deviation of `y`, the smallest pivot share and
/// how far ST moves with twice the ridge. Returns 0, 1 when a size does not match, or 2 when the
/// terms cannot be told apart.
pub fn surrogate(g: Terms, y: &[f64], ridge: f64, out: &mut [f64]) -> i32 {
    fit_outputs(&g, y, ridge, true, out)
}

/// The work of [`surrogate`]. Without `errors` it leaves out the pass for the explained variance and
/// the leave-one-out error.
fn fit_outputs(g: &Terms, y: &[f64], ridge: f64, errors: bool, out: &mut [f64]) -> i32 {
    if !g.fits(y) {
        return 1;
    }
    let (d, n, p) = (g.d(), g.n(), g.terms());
    let (m, width) = (y.len() / n, 3 * d + QUALITY);
    if out.len() != m * width {
        return 1;
    }
    let count = n as f64;
    let mean: Vec<f64> = y.chunks_exact(n).map(|y| sum_of(y) / count).collect();
    let mut l1 = filled(p * p, 0.0);
    let mut table = filled(d * (g.degree + 1) * ROWS, 0.0);
    let mut phi = filled(p * ROWS, 0.0);
    let mut b = filled(m * p, 0.0);
    for from in (0..n).step_by(ROWS) {
        let k = ROWS.min(n - from);
        let phi = &mut phi[..p * k];
        g.design(from, k, &mut table, phi);
        gram(NO_TRANS, p, k, 1.0, phi, k, 1.0, &mut l1, p);
        add_right(phi, y, &mean, from, k, &mut b);
    }
    let square: Vec<f64> = (0..p).map(|t| l1[t * p + t]).collect();
    let level = sum_of(&square) / p as f64;
    // The shift keeps rounding from making a pivot negative. It only changes the basis, not the fit.
    let shift = level * (1e-12 + 1e-15 * p as f64);
    for t in 0..p {
        l1[t * p + t] += shift;
    }
    if !cholesky(&mut l1, p) {
        return 2;
    }
    let mut across = identity(p);
    solve_lower(&l1, p, &mut across, p);
    let mut k1 = filled(p * p, 0.0);
    gram(NO_TRANS, p, p, 1.0, &across, p, 0.0, &mut k1, p);

    let least = (0..p).fold(f64::INFINITY, |least, t| {
        least.min(l1[t * p + t] * l1[t * p + t] / square[t])
    });
    let clear = least > CLEAR;
    let mut inner = filled(p * p, 0.0);
    if clear {
        // The factor holds for the Gram matrix with the shift, so the shift comes off again.
        for t in 0..p {
            for j in t * p..=t * p + t {
                inner[j] = -shift * k1[j];
            }
            inner[t * p + t] += 1.0;
        }
        for b in b.chunks_exact_mut(p) {
            solve_lower(&l1, p, b, 1);
        }
    } else {
        b.fill(0.0);
        for from in (0..n).step_by(ROWS) {
            let k = ROWS.min(n - from);
            let phi = &mut phi[..p * k];
            g.design(from, k, &mut table, phi);
            solve_lower(&l1, p, phi, k);
            gram(NO_TRANS, p, k, 1.0, phi, k, 1.0, &mut inner, p);
            add_right(phi, y, &mean, from, k, &mut b);
        }
    }
    let own = Sample {
        p,
        l1: &l1,
        k: &k1,
        inner: &inner,
        square: &square,
        b: &b,
        mean: &mean,
    };
    let (used, share, plain) = own.choose_ridge(ridge);
    let Some(fit) = (if clear { plain } else { own.solve(used) }) else {
        return 2;
    };
    let twice = own.solve(2.0 * used);
    let mut error = filled(2 * m, 0.0);
    if errors {
        let safe = || own.solve(used.max(1e-10 * level));
        let fits = Fits {
            fit: &fit,
            twice: twice.as_ref(),
            default: ridge.is_nan(),
        };
        if !fits.errors(g, y, &own, safe, &mut table, &mut phi, &mut error) {
            return 2;
        }
    }
    for (q, (values, out)) in y
        .chunks_exact(n)
        .zip(out.chunks_exact_mut(width))
        .enumerate()
    {
        let constant = values.iter().all(|&v| v == values[0]);
        let var = sum_squares(values, mean[q]) / count;
        let (indices, quality) = out.split_at_mut(3 * d);
        let moved = own.indices(g, &fit, twice.as_ref(), q, constant, indices);
        let known = |v: f64| if constant { f64::NAN } else { v };
        quality[0] = known(1.0 - error[m + q] / count / var);
        quality[1] = (error[q] / count).sqrt();
        quality[2] = known(var.sqrt());
        quality[3] = share;
        quality[4] = moved;
    }
    0
}

/// The fit that the errors belong to, and the one with twice the ridge.
struct Fits<'a> {
    fit: &'a Solved,
    twice: Option<&'a Solved>,
    default: bool,
}

impl Fits<'_> {
    /// Adds the squared leave-one-out errors of each output to the first half of `error`, and the
    /// squared residuals to the second. False when a fit fails.
    ///
    /// The default ridge is too small for a row that the fit meets exactly: the residual and
    /// `1 - leverage` are both rounding. Such a row, which twice the ridge gives away, takes its
    /// error from the fit that `safe` gives.
    #[allow(clippy::too_many_arguments)]
    fn errors(
        &self,
        g: &Terms,
        y: &[f64],
        own: &Sample,
        safe: impl Fn() -> Option<Solved>,
        table: &mut [f64],
        phi: &mut [f64],
        error: &mut [f64],
    ) -> bool {
        let (n, p, m) = (g.n(), own.p, own.mean.len());
        let mut held: Option<Solved> = None;
        let mut turned = filled(p * ROWS, 0.0);
        let mut part = [0.0; ROWS];
        let (mut left, mut left_twice, mut left_safe) = ([0.0; ROWS], [0.0; ROWS], [0.0; ROWS]);
        for from in (0..n).step_by(ROWS) {
            let k = ROWS.min(n - from);
            let phi = &mut phi[..p * k];
            g.design(from, k, table, phi);
            solve_lower(own.l1, p, phi, k);
            margins(&self.fit.l, phi, p, k, &mut turned, &mut left[..k]);
            let close = self.default && left[..k].iter().any(|&v| v < 1e-6);
            if close {
                if held.is_none() {
                    held = safe();
                }
                let (Some(safe), Some(twice)) = (&held, self.twice) else {
                    return false;
                };
                margins(&twice.l, phi, p, k, &mut turned, &mut left_twice[..k]);
                margins(&safe.l, phi, p, k, &mut turned, &mut left_safe[..k]);
            }
            for q in 0..m {
                let values = &y[q * n + from..][..k];
                for (to, v) in part.iter_mut().zip(values) {
                    *to = v - own.mean[q];
                }
                for (z, phi) in self.fit.z[q * p..].iter().zip(phi.chunks_exact(k)) {
                    add_scaled(-z, phi, &mut part[..k]);
                }
                for s in 0..k {
                    let (mut rest, mut margin) = (part[s], left[s]);
                    error[m + q] += rest * rest;
                    let made = left[s] < 1e3 * f64::EPSILON || left[s] < left_twice[s] / 1.5;
                    if let Some(safe) = held.as_ref().filter(|_| close && made) {
                        rest = values[s] - own.mean[q];
                        for t in 0..p {
                            rest -= safe.z[q * p + t] * phi[t * k + s];
                        }
                        margin = left_safe[s];
                    }
                    let alone = rest / margin.max(LEVERAGE_CLIP);
                    error[q] += alone * alone;
                }
            }
        }
        true
    }
}

/// How often each resample drew each row, `(r, n)`, or None for a row that does not exist.
fn counts_of(rows: &[i32], n: usize) -> Option<Vec<f64>> {
    let mut counts = filled(rows.len(), 0.0);
    for (rows, counts) in rows.chunks_exact(n).zip(counts.chunks_exact_mut(n)) {
        for &row in rows {
            *counts.get_mut(usize::try_from(row).ok()?)? += 1.0;
        }
    }
    Some(counts)
}

/// Refits every output on resamples of the rows, with the arguments of [`surrogate`]. `rows`,
/// `(r, n)`, holds the rows that each resample drew. The default ridge follows each resample.
///
/// `out`, `(r, m, 3 d + 1)`, receives S1, ST and the Shapley effects, and then 1 for an unreliable
/// fit: a pivot share below 1e-9, or an ST that moves by more than 1e-3 with twice the ridge. The
/// indices are NaN for an output that is constant on the rows drawn, and for a fit that fails.
/// Returns 0, or 1 when a size does not match.
///
/// A resample with a pivot share of `ENOUGH` or less gets a fit of its own. The others share the
/// polynomials of each block of rows. The memory is `r terms^2` numbers, so the caller passes few
/// resamples at a time.
pub fn surrogate_draws(g: Terms, y: &[f64], ridge: f64, rows: &[i32], out: &mut [f64]) -> i32 {
    if !g.fits(y) {
        return 1;
    }
    let (d, n, p) = (g.d(), g.n(), g.terms());
    let (m, r, width) = (y.len() / n, rows.len() / n, 3 * d + 1);
    if r == 0 || rows.len() != r * n || out.len() != r * m * width {
        return 1;
    }
    let Some(counts) = counts_of(rows, n) else {
        return 1;
    };
    // Any offset will do. A value that is not finite only matters to a resample that drew it.
    let mean: Vec<f64> = y
        .chunks_exact(n)
        .map(|y| {
            y.iter()
                .filter(|v| v.is_finite())
                .fold(0.0, |sum, v| sum + v / n as f64)
        })
        .collect();
    let (grams, b) = sums(&g, y, &mean, &counts);
    // The fits stay in the basis of `Phi`.
    let same = identity(p);
    for (i, out) in out.chunks_exact_mut(m * width).enumerate() {
        let inner = &grams[i * p * p..(i + 1) * p * p];
        let square: Vec<f64> = (0..p).map(|t| inner[t * p + t]).collect();
        let own = Sample {
            p,
            l1: &same,
            k: &same,
            inner,
            square: &square,
            b: &b[i * m * p..(i + 1) * m * p],
            mean: &mean,
        };
        let (used, share, plain) = own.choose_ridge(ridge);
        // A share that is NaN needs a fit of its own too.
        let enough = share > ENOUGH;
        if !enough {
            refit(&g, y, ridge, &rows[i * n..(i + 1) * n], out);
            continue;
        }
        let clear = share > CLEAR && ridge.is_nan();
        let fit = if clear || !ridge.is_nan() {
            plain
        } else {
            own.solve(used)
        };
        let Some(fit) = fit else {
            refit(&g, y, ridge, &rows[i * n..(i + 1) * n], out);
            continue;
        };
        let twice = if clear { None } else { own.solve(2.0 * used) };
        let counts = &counts[i * n..(i + 1) * n];
        for (q, out) in out.chunks_exact_mut(width).enumerate() {
            let constant = is_constant_on(&y[q * n..(q + 1) * n], counts);
            let (indices, weak) = out.split_at_mut(3 * d);
            let moved = own.indices(&g, &fit, twice.as_ref(), q, constant, indices);
            weak[0] = f64::from(moved > MOVED);
        }
    }
    0
}

/// The Gram matrix of each resample, `(r, p, p)`, and its right-hand sides, `(r, m, p)`.
fn sums(g: &Terms, y: &[f64], mean: &[f64], counts: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (n, p, m) = (g.n(), g.terms(), mean.len());
    let r = counts.len() / n;
    let mut grams = filled(r * p * p, 0.0);
    let mut b = filled(r * m * p, 0.0);
    let mut table = filled(g.d() * (g.degree + 1) * ROWS, 0.0);
    let mut phi = filled(p * ROWS, 0.0);
    // The rows that a resample drew, each times the square root of its count.
    let mut drawn = filled(p * ROWS, 0.0);
    let mut part = [0.0; ROWS];
    let mut taken: Vec<(usize, f64)> = Vec::with_capacity(ROWS);
    for from in (0..n).step_by(ROWS) {
        let k = ROWS.min(n - from);
        let phi = &mut phi[..p * k];
        g.design(from, k, &mut table, phi);
        for i in 0..r {
            taken.clear();
            let own = counts[i * n + from..][..k].iter().enumerate();
            taken.extend(own.filter(|(_, &c)| c > 0.0).map(|(s, c)| (s, c.sqrt())));
            let held = taken.len();
            if held == 0 {
                continue;
            }
            let drawn = &mut drawn[..p * held];
            for (to, phi) in drawn.chunks_exact_mut(held).zip(phi.chunks_exact(k)) {
                for (to, &(s, root)) in to.iter_mut().zip(&taken) {
                    *to = root * phi[s];
                }
            }
            let own = &mut grams[i * p * p..(i + 1) * p * p];
            gram(NO_TRANS, p, held, 1.0, drawn, held, 1.0, own, p);
            for q in 0..m {
                for (to, &(s, root)) in part.iter_mut().zip(&taken) {
                    *to = root * (y[q * n + from + s] - mean[q]);
                }
                let b = &mut b[(i * m + q) * p..][..p];
                for (to, drawn) in b.iter_mut().zip(drawn.chunks_exact(held)) {
                    *to += dot(drawn, &part[..held]);
                }
            }
        }
    }
    (grams, b)
}

/// The part of `out` in [`surrogate_draws`] for one resample, from a fit on its rows.
fn refit(g: &Terms, y: &[f64], ridge: f64, rows: &[i32], out: &mut [f64]) {
    let (d, n) = (g.d(), rows.len());
    let m = y.len() / n;
    let mut x = Vec::with_capacity(n * d);
    for &row in rows {
        x.extend_from_slice(&g.x[row as usize * d..][..d]);
    }
    let mut own_y = Vec::with_capacity(m * n);
    for y in y.chunks_exact(n) {
        own_y.extend(rows.iter().map(|&row| y[row as usize]));
    }
    let mut found = filled(m * (3 * d + QUALITY), f64::NAN);
    let code = fit_outputs(&Terms { x: &x, ..*g }, &own_y, ridge, false, &mut found);
    for (out, found) in out
        .chunks_exact_mut(3 * d + 1)
        .zip(found.chunks_exact(3 * d + QUALITY))
    {
        let (share, moved) = (found[3 * d + 3], found[3 * d + 4]);
        out[..3 * d].copy_from_slice(&found[..3 * d]);
        out[3 * d] = f64::from(code != 0 || share < 1e-9 || moved > MOVED);
    }
}

/// Whether `y` has one value on the rows with a count.
fn is_constant_on(y: &[f64], counts: &[f64]) -> bool {
    let mut held = y.iter().zip(counts).filter(|(_, &c)| c > 0.0);
    let first = held.next().map(|(v, _)| v);
    // A NaN differs from itself, so it is not constant.
    first.is_none_or(|first| !first.is_nan() && held.all(|(v, _)| v == first))
}
