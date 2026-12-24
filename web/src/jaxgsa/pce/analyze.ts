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
 * `explainedVariance` is NaN for a constant output (no variance to explain).
 */
export interface PceDiagnostics {
  /** Sample variance of the fitted values over the sample variance of Y. */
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
  /** Present when `options.diagnostics` is true. */
  diagnostics?: PceDiagnostics;
}

/**
 * Port of the `explained_variance` and `cv_rmse` definitions in
 * `pce/_analyze.py`, on host arrays.
 *
 * - explained_variance = var(Phi c) / var(Y), both sample (ddof 0) variances
 *   over the fitted rows; NaN when Y is constant (`_is_constant_slice`).
 * - cv_rmse = the root mean square of the leave-one-out residuals.
 */
export function fitDiagnostics(
  y: Float64Array,
  yhat: Float64Array,
  loo: Float64Array,
): Pick<PceDiagnostics, "explainedVariance" | "cvRmse" | "stdY"> {
  const n = y.length;
  let mean = 0;
  let meanHat = 0;
  let yMin = Infinity;
  let yMax = -Infinity;

  for (let i = 0; i < n; i++) {
    mean += y[i];
    meanHat += yhat[i];
    yMin = Math.min(yMin, y[i]);
    yMax = Math.max(yMax, y[i]);
  }

  mean /= n;
  meanHat /= n;

  let varY = 0;
  let varHat = 0;
  let sse = 0;

  for (let i = 0; i < n; i++) {
    varY += (y[i] - mean) ** 2;
    varHat += (yhat[i] - meanHat) ** 2;
    sse += loo[i] ** 2;
  }

  varY /= n;
  varHat /= n;

  return {
    explainedVariance: yMax === yMin ? NaN : varHat / varY,
    cvRmse: Math.sqrt(sse / n),
    stdY: Math.sqrt(varY),
  };
}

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

  const { xRef, inputTypes } = mapToReference(xf, problem);
  // SAFETY: the design matrix is float64, (N, n_terms) row by row.
  const phi = buildDesignMatrix(xRef, mi, inputTypes, effOrder).dataSync() as Float64Array;
  const fit = solveRidge(triangleOf(phi, mi.nTerms, [yf]), options.ridge);
  const [c] = fit.coefficients;

  // SAFETY: the coefficients are a host Float64Array, never shared memory.
  const coeffs = np.array(c as Float64Array<ArrayBuffer>, { dtype: np.float64 });

  if (!options.diagnostics) return { coeffs, mi, order: effOrder };
  const yhat = predict(phi, c);
  const quality = fitDiagnostics(yf, yhat, looResiduals(phi, yf, yhat, fit, 0, options.ridge === undefined));

  return {
    coeffs,
    mi,
    order: effOrder,
    diagnostics: {
      ...quality,
      pivotShare: fit.pivotShare,
      // The fit of a constant output is rounding error, which any ridge moves.
      ridgeSensitivity: Number.isNaN(quality.explainedVariance) ? 0 : ridgeSensitivity(fit, 0, (v) => totalIndex(v, mi)),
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

  return { S1, ST, order: fit.order, diagnostics: fit.diagnostics };
}
