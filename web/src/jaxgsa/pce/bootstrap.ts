/**
 * Intervals of the PCE indices and the Shapley effects. Every resample is a new
 * least-squares fit, on rows of the full design matrix with the ridge of the
 * point estimate. The outputs of one table share the rows and the factor.
 */

import { bootstrap, countRows, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { ProblemSpec } from "../sampling";
import { autoOrder, buildDesignMatrix, buildMultiIndex, mapToReference } from "./engine";

const RIDGE = 1e-8;

/** Factor the lower half of `gram` in place (Cholesky). False when it is not positive definite. */
function factor(gram: Float64Array, terms: number): boolean {
  for (let j = 0; j < terms; j++) {
    for (let k = 0; k <= j; k++) {
      let sum = gram[j * terms + k];

      for (let m = 0; m < k; m++) sum -= gram[j * terms + m] * gram[k * terms + m];

      if (j !== k) gram[j * terms + k] = sum / gram[k * terms + k];
      else if (sum > 0) gram[j * terms + j] = Math.sqrt(sum);
      else return false;
    }
  }

  return true;
}

/** Solve with the factor, in place. */
function solve(low: Float64Array, terms: number, b: Float64Array): void {
  for (let j = 0; j < terms; j++) {
    let sum = b[j];

    for (let m = 0; m < j; m++) sum -= low[j * terms + m] * b[m];
    b[j] = sum / low[j * terms + j];
  }

  for (let j = terms - 1; j >= 0; j--) {
    b[j] /= low[j * terms + j];

    for (let m = 0; m < j; m++) b[m] -= low[j * terms + m] * b[j];
  }
}

const INDICES = ["S1", "ST", "Sh"] as const;

export type SurrogateIndex = (typeof INDICES)[number];

/** `ys` holds one array per output. The answer has the same order. */
export function bootstrapSurrogate(problem: ProblemSpec, x: Float64Array, ys: Float64Array[], order: number, options: BootstrapOptions): Intervals<SurrogateIndex>[] {
  const D = problem.names.length;
  const n = x.length / D;
  const fitted = autoOrder(D, n, order);
  const mi = buildMultiIndex(D, fitted);
  const terms = mi.nTerms;
  const { xRef, inputTypes } = mapToReference(x, problem);
  // SAFETY: the design matrix is float64, (n, terms) row by row.
  const phi = buildDesignMatrix(xRef, mi, inputTypes, fitted).dataSync() as Float64Array;
  const active = Array.from({ length: terms }, (_, t) => Array.from({ length: D }, (_, d) => d).filter((d) => mi.flat[t * D + d] > 0));
  const gram = new Float64Array(terms * terms);
  const sides = ys.map(() => new Float64Array(terms));

  /** The indices of every output, for one set of rows: outputs × (S1, ST, Sh) × inputs. */
  const fit = (rows: Int32Array): Float64Array => {
    const counts = countRows(rows, n);
    const out = new Float64Array(ys.length * 3 * D).fill(NaN);
    gram.fill(0);

    for (const side of sides) side.fill(0);

    for (let i = 0; i < n; i++) {
      if (counts[i] === 0) continue;
      const row = phi.subarray(i * terms, (i + 1) * terms);

      for (let j = 0; j < terms; j++) {
        const weight = counts[i] * row[j];
        const base = j * terms;

        for (let k = 0; k <= j; k++) gram[base + k] += weight * row[k];

        for (let q = 0; q < ys.length; q++) sides[q][j] += weight * ys[q][i];
      }
    }

    for (let j = 0; j < terms; j++) gram[j * terms + j] += RIDGE;

    if (!factor(gram, terms)) return out;

    for (const [q, side] of sides.entries()) {
      const own = ys[q];

      // Equal outputs have no variance to share out. The fit would divide rounding errors.
      if (rows.every((i) => own[i] === own[rows[0]])) continue;
      solve(gram, terms, side);
      let sum = 0;

      for (let t = 1; t < terms; t++) sum += side[t] ** 2;
      const at = q * 3 * D;
      out.fill(0, at, at + 3 * D);

      for (let t = 1; t < terms; t++) {
        const share = side[t] ** 2 / sum;

        for (const d of active[t]) {
          if (active[t].length === 1) out[at + d] += share;
          out[at + D + d] += share;
          out[at + 2 * D + d] += share / active[t].length;
        }
      }
    }

    return out;
  };

  // One pass over the resamples serves every output, so an output's indices get names of their own.
  const names = ys.flatMap((_, q) => INDICES.map((k) => `${k} ${q}`));

  const { conf, dropped } = bootstrap(names, n, D, options, (rows) => {
    const all = fit(rows);

    return Object.fromEntries(names.map((name, at) => [name, all.subarray(at * D, (at + 1) * D)]));
  });

  return ys.map((_, q) => ({
    conf: { S1: conf[`S1 ${q}`], ST: conf[`ST ${q}`], Sh: conf[`Sh ${q}`] },
    droppedDraws: INDICES.reduce((a, k) => a + dropped[`${k} ${q}`], 0),
  }));
}
