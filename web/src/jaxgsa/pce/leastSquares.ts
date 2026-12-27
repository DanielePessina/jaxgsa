/**
 * The least-squares part of the PCE fit, on host arrays: QR, the choice of the
 * ridge, and the numbers that say how much the data and the ridge decide. Port
 * of the float64 path of `ridge_qr`, `resolve_ridge`, `fold_ridge`,
 * `ridge_sensitivity`, `loo_fit` and `loo_residuals` in
 * `src/jaxgsa/pce/_engine.py`.
 *
 * QR works on the design itself. The normal equations square its condition
 * number, and lose the small directions of inputs that fill a part of their
 * ranges.
 */

const EPS = Number.EPSILON;

/** Relative ridge of a design that is singular to rounding (`SINGULAR_RIDGE_REL`). */
const SINGULAR_RIDGE_REL = 1e-12;

const RIDGE_SHARE_SLOPE = 30;

const RIDGE_BAND_LOW = 1e-20;

const RIDGE_BAND_HIGH = 1e-16;

/** Smallest relative ridge of the leave-one-out error of an interpolated row. */
const LOO_RIDGE_REL = 1e-10;

const LOO_FALLBACK_GATE = 1e-6;

/** Keeps `1 - h` away from zero (`_LEVERAGE_CLIP`). */
const LEVERAGE_CLIP = 1e-13;

/** Below this pivot share a design is near singular (`ILL_CONDITIONED_PIVOT_THRESHOLD` in `fit_quality.py`). */
export const NEAR_SINGULAR = 1e-9;

/** Above this move of ST the ridge decides a part of the indices (`RIDGE_SENSITIVITY_THRESHOLD`). */
export const RIDGE_SENSITIVITY = 1e-3;

/** A least-squares problem as a triangle: `r` by columns, (terms, terms), and one right-hand side per output. */
export interface Triangle {
  terms: number;
  r: Float64Array[];
  z: Float64Array[];
}

export interface RidgeFit extends Triangle {
  /** One array of coefficients per output. */
  coefficients: Float64Array[];
  ridge: number;
  /** Smallest part of a term that the terms before it do not explain, 0 to 1. */
  pivotShare: number;
}

/** Reflect `columns` so that the entries of column `j` from `from` to `to` go into `top[j]`. */
function reflect(top: Float64Array[], columns: Float64Array[], j: number, from: number, to: number): void {
  const own = columns[j];
  let squares = 0;

  for (let i = from; i < to; i++) squares += own[i] ** 2;

  if (squares === 0) return;
  const head = top[j][j];
  const alpha = head > 0 ? -Math.sqrt(head ** 2 + squares) : Math.sqrt(head ** 2 + squares);
  const v0 = head - alpha;
  const scale = 2 / (v0 ** 2 + squares);

  for (let k = j + 1; k < columns.length; k++) {
    const other = columns[k];
    let dot = v0 * top[k][j];

    for (let i = from; i < to; i++) dot += own[i] * other[i];
    dot *= scale;
    top[k][j] -= dot * v0;

    for (let i = from; i < to; i++) other[i] -= dot * own[i];
  }

  top[j][j] = alpha;
}

/** The triangle of `|phi c - y|^2`. `phi` is (n, terms), row by row. */
export function triangleOf(phi: Float64Array, terms: number, ys: Float64Array[]): Triangle {
  const n = phi.length / terms;
  const columns = [...Array.from({ length: terms }, (_, t) => Float64Array.from({ length: n }, (_v, i) => phi[i * terms + t])), ...ys.map((y) => y.slice())];
  const top = columns.map(() => new Float64Array(terms));

  // Below an empty row in the place of the triangle, so that both steps share one reflection.
  for (let j = 0; j < terms; j++) reflect(top, columns, j, 0, n);

  return { terms, r: top.slice(0, terms), z: top.slice(terms) };
}

/** The triangle of the same problem with `ridge |c|^2` added. */
function addRidge({ terms, r, z }: Triangle, ridge: number): Triangle {
  const top = [...r, ...z].map((c) => c.slice());
  const lower = top.map(() => new Float64Array(terms));

  for (let j = 0; j < terms; j++) lower[j][j] = Math.sqrt(ridge);

  // Only the first j + 1 rows of the ridge part are filled when column j goes.
  for (let j = 0; j < terms; j++) reflect(top, lower, j, 0, j + 1);

  return { terms, r: top.slice(0, terms), z: top.slice(terms) };
}

export function solveTriangle({ terms, r }: Triangle, right: Float64Array): Float64Array {
  const c = right.slice();

  for (let j = terms - 1; j >= 0; j--) {
    c[j] /= r[j][j];

    for (let i = 0; i < j; i++) c[i] -= r[j][i] * c[j];
  }

  return c;
}

const squaresOf = (column: Float64Array) => column.reduce((sum, v) => sum + v ** 2, 0);

/** Mean of the diagonal of `R^T R`. */
const meanDiagonal = ({ r, terms }: Triangle) => r.reduce((sum, c) => sum + squaresOf(c), 0) / terms;

/** `unridged_share`: a column of zeros counts as 0. */
function pivotShareOf({ r }: Triangle): number {
  return Math.min(...r.map((c, j) => (squaresOf(c) > 0 ? c[j] ** 2 / squaresOf(c) : 0)));
}

/** `default_ridge_rel`: the ridge over the mean diagonal, continuous in the share. */
function defaultRidgeRel(share: number): number {
  const t = Math.min(1, Math.max(1e-300, share));

  if (t <= RIDGE_BAND_LOW) return Math.max(SINGULAR_RIDGE_REL, RIDGE_SHARE_SLOPE * Math.sqrt(t));
  const atLow = Math.max(SINGULAR_RIDGE_REL, RIDGE_SHARE_SLOPE * Math.sqrt(RIDGE_BAND_LOW));
  const part = Math.min(1, Math.log(t / RIDGE_BAND_LOW) / Math.log(RIDGE_BAND_HIGH / RIDGE_BAND_LOW));

  return atLow * Math.exp(part * Math.log(EPS / atLow));
}

/** The fit from its triangle. Without a `ridge`, the design decides: rounding level for real data. */
export function solveRidge(plain: Triangle, ridge?: number): RidgeFit {
  const share = pivotShareOf(plain);
  const lambda = ridge ?? defaultRidgeRel(share) * meanDiagonal(plain);
  const full = addRidge(plain, lambda);

  return {
    ...full,
    ridge: lambda,
    pivotShare: ridge === undefined ? share : pivotShareOf(full),
    coefficients: full.z.map((z) => solveTriangle(full, z)),
  };
}

/** The largest distance between two sets of numbers. Distances that are not finite do not count. */
const largestMove = (now: Float64Array, then: Float64Array) => Math.max(0, ...Array.from(now, (v, d) => Math.abs(then[d] - v)).filter(Number.isFinite));

/** How far the ST of any input moves when the ridge doubles (`ridge_sensitivity`). `total` gives ST from coefficients. */
export function ridgeSensitivity(fit: RidgeFit, output: number, total: (c: Float64Array) => Float64Array): number {
  const doubled = addRidge({ ...fit, z: [fit.z[output]] }, fit.ridge);

  return largestMove(total(fit.coefficients[output]), total(solveTriangle(doubled, doubled.z[0])));
}

/**
 * A cheap stand-in for `ridgeSensitivity`: the first step of a series for the
 * coefficients at twice the ridge. In every direction of the design it moves
 * them once to twice as far as the exact fit does.
 */
export function ridgeShift({ terms, r, coefficients, ridge }: RidgeFit, output: number, total: (c: Float64Array) => Float64Array): number {
  const c = coefficients[output];
  const w = c.slice();

  for (let j = 0; j < terms; j++) {
    for (let k = 0; k < j; k++) w[j] -= r[j][k] * w[k];
    w[j] /= r[j][j];
  }

  const step = solveTriangle({ terms, r, z: [] }, w);

  return largestMove(total(c), total(c.map((v, t) => v - ridge * step[t])));
}

/** The leverage of every row, not clipped. */
function leverageOf(phi: Float64Array, { terms, r }: Triangle): Float64Array {
  const n = phi.length / terms;
  const w = new Float64Array(terms);
  const out = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < terms; j++) {
      const column = r[j];
      let v = phi[i * terms + j];

      for (let k = 0; k < j; k++) v -= column[k] * w[k];
      w[j] = v / column[j];
      out[i] += w[j] ** 2;
    }
  }

  return out;
}

export function predict(phi: Float64Array, c: Float64Array): Float64Array {
  const terms = c.length;

  return Float64Array.from({ length: phi.length / terms }, (_, i) => {
    let v = 0;

    for (let t = 0; t < terms; t++) v += phi[i * terms + t] * c[t];

    return v;
  });
}

const looOf = (y: Float64Array, fitted: Float64Array, leverage: Float64Array) =>
  y.map((v, i) => (v - fitted[i]) / (1 - Math.min(Math.max(leverage[i], 0), 1 - LEVERAGE_CLIP)));

/**
 * Leave-one-out residuals. With the default ridge, a row that the fit
 * interpolates has a residual and a margin of rounding size. Such a row takes
 * its residual from a fit with a larger ridge, as in Python.
 */
export function looResiduals(phi: Float64Array, y: Float64Array, fitted: Float64Array, fit: RidgeFit, output: number, isDefaultRidge: boolean): Float64Array {
  const leverage = leverageOf(phi, fit);
  const loo = looOf(y, fitted, leverage);

  if (!isDefaultRidge || leverage.every((h) => 1 - h >= LOO_FALLBACK_GATE)) return loo;
  const one = { terms: fit.terms, r: fit.r, z: [fit.z[output]] };
  const larger = addRidge(one, Math.max(0, LOO_RIDGE_REL * (meanDiagonal(fit) - fit.ridge) - fit.ridge));
  const doubled = leverageOf(phi, addRidge(one, fit.ridge));
  const safe = looOf(y, predict(phi, solveTriangle(larger, larger.z[0])), leverageOf(phi, larger));

  return loo.map((v, i) => {
    const margin = 1 - leverage[i];

    // The ridge made this margin when it doubles together with the ridge.
    return margin < 1e3 * EPS || margin < (1 - doubled[i]) / 1.5 ? safe[i] : v;
  });
}
