/**
 * Shapley-effect aggregation for the PCE backend (Owen, 2014): each expansion
 * term's variance share is split equally among the parameters active in it.
 *
 * Port of `src/jaxgsa/shapley/_engine.py` (`shapley_from_variances` +
 * `_normalize_partial_variances`) and the PCE branch of
 * `src/jaxgsa/shapley/_analyze.py`:
 *
 *   partial = coeffs[1:]**2
 *   membership = mi[1:] > 0                      (n_terms-1, D) 0/1
 *   V = partial / sum(partial)                   normalized variance shares
 *   card = sum(membership, axis=1)               |u| per term
 *   Sh = (V / card) @ membership                 split evenly per participant
 *
 * The aggregation matmul runs in jax-js `np` (float64); the membership mask is
 * built host-side from the multi-index. S1 and ST come from the same fit by
 * `sobolFromCoefficients`, as in `analyzePce`.
 */

import { numpy as np } from "@jax-js/jax";
import type { ProblemSpec } from "../sampling";
import { fitPce, orUndefined, type PceDiagnostics, type PceFitOptions } from "../pce/analyze";
import { activeInputs, sobolFromCoefficients, type MultiIndex } from "../pce/engine";

/** Shapley effects and Sobol indices, with the PCE fit they were read from. */
export interface ShapleyPceResult {
  Sh: Float64Array;
  S1: Float64Array;
  ST: Float64Array;
  /** Polynomial degree actually fitted (autoOrder may lower the request). */
  order: number;
  /** Present when `options.diagnostics` is true. */
  diagnostics?: PceDiagnostics;
}

/**
 * Shapley effects from PCE coefficients, (D,), as the shared
 * `shapley_from_variances` tail gives them. They sum to 1. `coeffs` is consumed
 * (moved in); pass `.ref` when the caller still needs it.
 */
export function shapleyFromPceCoefficients(coeffs: np.Array, mi: MultiIndex): Float64Array {
  // partial = coeffs[1:]**2; V = partial / sum(partial), NaN when the total is below the normal numbers.
  const nonConst = coeffs.slice([1]); // (n_terms-1,) — coeffs consumed
  const partial = np.square(nonConst); // (n_terms-1,) — nonConst consumed
  const total = np.sum(partial.ref, 0); // 0-d — partial ref'd (two uses)
  const isZero = np.less(total.ref, 2 ** -1022); // total ref'd (two uses)
  const V = np.where(isZero, np.nan, np.divide(partial, total)); // isZero, partial, total consumed

  // membership = mi[1:] > 0 as 0/1 float64; card = |u| per term.
  // SAFETY: the mask is a new host Float64Array.
  const membership = np
    .array(activeInputs(mi).slice(mi.D) as Float64Array<ArrayBuffer>, { dtype: np.float64 })
    .reshape([mi.nTerms - 1, mi.D]); // (n_terms-1, D)

  const card = np.sum(membership.ref, 1); // (n_terms-1,) — membership ref'd (used once more)
  const Sh = np.matmul(np.divide(V, card), membership); // (D,) — V, card, membership consumed

  // SAFETY: jax-js dataSync returns float64 host buffers for float64 estimator outputs.
  return Sh.dataSync() as Float64Array;
}

/**
 * `analyzeShapleyPce`: run the same PCE fit as `analyzePce` (shared `fitPce`)
 * and read the Shapley effects and S1/ST from its coefficients. `x` is (N, D)
 * row-major.
 */
export function analyzeShapleyPce(
  problem: ProblemSpec,
  x: Float64Array | number[],
  y: Float64Array | number[],
  options: PceFitOptions = {},
): ShapleyPceResult {
  const fit = fitPce(problem, x, y, options);
  const { S1, ST } = sobolFromCoefficients(fit.coeffs.ref, fit.mi); // coeffs ref'd; shapley consumes raw

  return {
    Sh: orUndefined(fit, shapleyFromPceCoefficients(fit.coeffs, fit.mi)),
    S1: orUndefined(fit, S1),
    ST: orUndefined(fit, ST),
    order: fit.order,
    diagnostics: fit.diagnostics,
  };
}
