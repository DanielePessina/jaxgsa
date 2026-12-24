/**
 * PCE analysis entry point: fit an orthonormal polynomial surrogate on an
 * arbitrary (X, Y) point cloud and read first/total-order Sobol indices off
 * the coefficients (Sudret 2008). Port of the single-pass fit path of
 * `src/jaxgsa/pce/_analyze.py` (`_fit_pce_core` + `indices` for a scalar
 * output): autoOrder -> mapToReference -> buildDesignMatrix -> QR with the
 * default ridge of the design (`leastSquares.ts`) -> sobolFromCoefficients, in
 * float64. The fit-quality diagnostics are ported too. S2 is not ported yet.
 */

import { numpy as np } from "@jax-js/jax";
import type { ProblemSpec } from "../sampling";
import {
  autoOrder,
  buildDesignMatrix,
  buildMultiIndex,
  mapToReference,
  sobolFromCoefficients,
  type MultiIndex,
} from "./engine";
import { findDependentInput } from "./dependence";
import { looResiduals, predict, ridgeSensitivity, solveRidge, triangleOf } from "./leastSquares";

export interface PceFitOptions {
  /** Maximum total polynomial degree (default 3, as in the Python analyze). */
  order?: number;
  /** Tikhonov parameter, as an absolute number. Left out, the design decides, as in Python. */
  ridge?: number;
  /** Maximum ratio of terms to samples before order is reduced (default 0.5). */
  fitRatio?: number;
  /** Also compute `explained_variance` and `cv_rmse` (default false). */
  diagnostics?: boolean;
}

/**
 * Fit-quality numbers for one output slice, as `analyze` reports them.
 * `explainedVariance` and `stdY` are NaN for a constant output (no variance to explain).
 */
export interface PceDiagnostics {
  /** 1 - the mean squared residual over the sample variance of Y, on the fitted rows. */
  explainedVariance: number;
  /** Exact leave-one-out RMSE from the hat-matrix diagonal, in the units of Y. */
  cvRmse: number;
  /** Sample standard deviation of Y (the scale `cvRmse` is judged against). */
  stdY: number;
  /** Smallest part of a term that the terms before it do not explain. Near 0, the design is near singular. */
  pivotShare: number;
  /** How far ST moves when the ridge doubles. */
  ridgeSensitivity: number;
}

export interface PceIndices {
  S1: Float64Array;
  ST: Float64Array;
  /** Polynomial degree actually fitted (autoOrder may lower the request). */
  order: number;
  /** Present when `options.diagnostics` is true. */
  diagnostics?: PceDiagnostics;
}

export interface PceFit {
  /** Fitted coefficients, (n_terms,) on the wasm device. Consumed by the caller. */
  coeffs: np.Array;
  /** The multi-index the coefficients are ordered against. */
  mi: MultiIndex;
  /** Effective polynomial degree after _auto_order. */
  order: number;
  /** Every value of the output is the same, so the coefficients are rounding error and the indices are undefined. */
  constant: boolean;
  /** Present when `options.diagnostics` is true. */
  diagnostics?: PceDiagnostics;
}

/**
 * Port of the `explained_variance` and `cv_rmse` definitions in
 * `pce/_analyze.py`, on host arrays.
 *
 * - explained_variance = 1 - rmse^2 / var(Y), with the in-sample residuals and
 *   the sample (ddof 0) variance over the fitted rows; NaN when Y is constant.
 * - cv_rmse = the root mean square of the leave-one-out residuals.
 */
export function fitDiagnostics(
  y: Float64Array,
  yhat: Float64Array,
  loo: Float64Array,
): Pick<PceDiagnostics, "explainedVariance" | "cvRmse" | "stdY"> {
  const n = y.length;
  const mean = y.reduce((sum, v) => sum + v, 0) / n;
  const varY = isConstant(y) ? NaN : y.reduce((sum, v) => sum + (v - mean) ** 2, 0) / n;
  const squares = y.reduce((sum, v, i) => sum + (v - yhat[i]) ** 2, 0) / n;

  return {
    explainedVariance: 1 - squares / varY,
    cvRmse: Math.sqrt(loo.reduce((sum, v) => sum + v ** 2, 0) / n),
    stdY: Math.sqrt(varY),
  };
}

const isConstant = (y: Float64Array) => y.every((v) => v === y[0]);

/**
 * The shared PCE fit, mirroring `_fit_pce_core` for a scalar output: the
 * coefficients minimise |Phi c - Y|^2 + ridge |c|^2.
 *
 * `x` is (N, D) row-major. Returns the coefficients on device; the caller
 * owns the returned np.Array and must consume it exactly once (`.ref` if it
 * needs it twice).
 */
export function fitPce(
  problem: ProblemSpec,
  x: Float64Array | number[],
  y: Float64Array | number[],
  options: PceFitOptions = {},
): PceFit {
  const order = options.order ?? 3;
  const fitRatio = options.fitRatio ?? 0.5;

  const xf = x instanceof Float64Array ? x : Float64Array.from(x);
  const yf = y instanceof Float64Array ? y : Float64Array.from(y);
  const D = problem.names.length;
  const N = xf.length / D;

  if (!Number.isInteger(N)) {
    throw new Error(`pce: x length ${xf.length} is not a multiple of D=${D}`);
  }

  const dependent = findDependentInput(xf, problem.names);

  if (dependent) {
    throw new Error(
      dependent.from.length === 0
        ? `pce: the input "${dependent.name}" has the same value in every row, so its indices are undefined`
        : `pce: the input "${dependent.name}" is a linear combination of ${dependent.from.join(", ")}, so the fit cannot tell their effects apart`,
    );
  }

  const effOrder = autoOrder(D, N, order, fitRatio);
  const mi = buildMultiIndex(D, effOrder);

  if (mi.nTerms > fitRatio * N) {
    throw new Error(`pce: ${N} rows cannot fit even the order-1 expansion (${mi.nTerms} terms for ${D} inputs, at fitRatio ${fitRatio})`);
  }

  const constant = isConstant(yf);

  const { xRef, inputTypes } = mapToReference(xf, problem);
  // SAFETY: the design matrix is float64, (N, n_terms) row by row.
  const phi = buildDesignMatrix(xRef, mi, inputTypes, effOrder).dataSync() as Float64Array;
  const fit = solveRidge(triangleOf(phi, mi.nTerms, [yf]), options.ridge);
  const [c] = fit.coefficients;

  // SAFETY: the coefficients are a host Float64Array, never shared memory.
  const coeffs = np.array(c as Float64Array<ArrayBuffer>, { dtype: np.float64 });

  if (!options.diagnostics) return { coeffs, mi, order: effOrder, constant };
  const yhat = predict(phi, c);
  const quality = fitDiagnostics(yf, yhat, looResiduals(phi, yf, yhat, fit, 0, options.ridge === undefined));

  return {
    coeffs,
    mi,
    order: effOrder,
    constant,
    diagnostics: {
      ...quality,
      pivotShare: fit.pivotShare,
      // The fit of a constant output is rounding error, which any ridge moves.
      ridgeSensitivity: constant ? 0 : ridgeSensitivity(fit, 0, (v) => totalIndex(v, mi)),
    },
  };
}

/** ST of every input, from coefficients. */
function totalIndex(c: Float64Array, { flat, D }: MultiIndex): Float64Array {
  const ST = new Float64Array(D);
  let all = 0;

  for (let t = 1; t < c.length; t++) {
    all += c[t] ** 2;

    for (let d = 0; d < D; d++) if (flat[t * D + d] > 0) ST[d] += c[t] ** 2;
  }

  return ST.map((v) => v / all);
}

/** The indices of a constant output are NaN, as in Python. */
export const orUndefined = ({ constant }: PceFit, values: Float64Array): Float64Array => (constant ? values.map(() => NaN) : values);

/**
 * `analyzePce`: fit the expansion on the given cloud and return first/total
 * Sobol indices, mirroring `jaxgsa.pce.analyze` for scalar output (no
 * diagnostics). `x` is (N, D) row-major.
 */
export function analyzePce(
  problem: ProblemSpec,
  x: Float64Array | number[],
  y: Float64Array | number[],
  options: PceFitOptions = {},
): PceIndices {
  const fit = fitPce(problem, x, y, options);

  const { S1, ST } = sobolFromCoefficients(fit.coeffs, fit.mi); // coeffs consumed

  return { S1: orUndefined(fit, S1), ST: orUndefined(fit, ST), order: fit.order, diagnostics: fit.diagnostics };
}
