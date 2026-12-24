/**
 * Intervals of the PCE indices and the Shapley effects. Every resample is a new
 * fit with the ridge of its own design. Port of `whitened_refit` in
 * `src/jaxgsa/pce/_engine.py`: with `Phi = Q R` and `W` the number of times each
 * row was drawn, the Cholesky factor `L` of `Q^T W Q` gives the triangle
 * `L^T R` of the drawn rows. `Q^T W Q` is well conditioned whatever `Phi` is.
 * A resample that nearly loses a direction of the design is fitted by QR.
 */

import { bootstrap, countRows, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { ProblemSpec } from "../sampling";
import { autoOrder, buildDesignMatrix, buildMultiIndex, mapToReference } from "./engine";
import { NEAR_SINGULAR, RIDGE_SENSITIVITY, ridgeShift, ridgeSensitivity, solveRidge, triangleOf, type Triangle } from "./leastSquares";

/** Smallest margin of a resample that `L` may serve (`WHITENED_MARGIN_MIN`, float64). */
const MARGIN_MIN = 1e-7;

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

/** A lower bound on the smallest eigenvalue of `L L^T`, from the norms of the inverse of `L`. */
function marginOf(low: Float64Array, terms: number): number {
  const rowSums = new Float64Array(terms);
  const column = new Float64Array(terms);
  let widest = 0;

  for (let c = 0; c < terms; c++) {
    let total = 0;

    for (let i = c; i < terms; i++) {
      let v = i === c ? 1 : 0;

      for (let m = c; m < i; m++) v -= low[i * terms + m] * column[m];
      column[i] = v / low[i * terms + i];
      const size = Math.abs(column[i]);
      rowSums[i] += size;
      total += size;
    }

    widest = Math.max(widest, total);
  }

  return 1 / (widest * rowSums.reduce((a, v) => Math.max(a, v), 0));
}

/** The rows of `phi` times the inverse of the triangle: the orthonormal factor `Q`, row by row. */
function whiten(phi: Float64Array, { terms, r }: Triangle): Float64Array {
  const q = new Float64Array(phi.length);

  for (let at = 0; at < phi.length; at += terms) {
    for (let j = 0; j < terms; j++) {
      const column = r[j];
      let v = phi[at + j];

      for (let k = 0; k < j; k++) v -= column[k] * q[at + k];
      q[at + j] = v / column[j];
    }
  }

  return q;
}

const INDICES = ["S1", "ST", "Sh"] as const;

export type SurrogateIndex = (typeof INDICES)[number];

export interface SurrogateIntervals extends Intervals<SurrogateIndex> {
  /** Draws whose design was near singular, or whose indices depend on the ridge. They stay in the interval. */
  weakDraws: number;
}

/** `ys` holds one array per output. The answer has the same order. */
export function bootstrapSurrogate(problem: ProblemSpec, x: Float64Array, ys: Float64Array[], order: number, options: BootstrapOptions): SurrogateIntervals[] {
  const D = problem.names.length;
  const n = x.length / D;
  const fitted = autoOrder(D, n, order);
  const mi = buildMultiIndex(D, fitted);
  const terms = mi.nTerms;
  const { xRef, inputTypes } = mapToReference(x, problem);
  // SAFETY: the design matrix is float64, (n, terms) row by row.
  const phi = buildDesignMatrix(xRef, mi, inputTypes, fitted).dataSync() as Float64Array;
  const full = triangleOf(phi, terms, []);
  const q = whiten(phi, full);
  const active = Array.from({ length: terms }, (_, t) => Array.from({ length: D }, (_, d) => d).filter((d) => mi.flat[t * D + d] > 0));
  const low = new Float64Array(terms * terms);
  const weakDraws = ys.map(() => 0);

  /** The triangle of the drawn rows, or null when it would lose too many digits. */
  const whitened = (counts: Float64Array): Triangle | null => {
    const means = ys.map((y) => y.reduce((sum, v, i) => (counts[i] > 0 ? sum + counts[i] * v : sum), 0) / n);
    const z = ys.map(() => new Float64Array(terms));
    low.fill(0);

    for (let i = 0; i < n; i++) {
      if (counts[i] === 0) continue;
      const row = q.subarray(i * terms, (i + 1) * terms);

      for (let j = 0; j < terms; j++) {
        const weight = counts[i] * row[j];
        const base = j * terms;

        for (let k = 0; k <= j; k++) low[base + k] += weight * row[k];
      }

      for (let o = 0; o < ys.length; o++) {
        const side = z[o];
        const value = counts[i] * (ys[o][i] - means[o]);

        for (let j = 0; j < terms; j++) side[j] += value * row[j];
      }
    }

    // A NaN margin fails this test too.
    if (!factor(low, terms) || !(marginOf(low, terms) > MARGIN_MIN)) return null;

    const r = full.r.map((column, k) => {
      const out = new Float64Array(terms);

      for (let m = 0; m <= k; m++) for (let i = 0; i <= m; i++) out[i] += low[m * terms + i] * column[m];

      return out;
    });

    for (const [o, side] of z.entries()) {
      for (let j = 0; j < terms; j++) {
        for (let m = 0; m < j; m++) side[j] -= low[j * terms + m] * side[m];
        side[j] /= low[j * terms + j];
      }

      // The mean goes back in: the first term of the polynomial is the constant 1.
      side[0] += r[0][0] * means[o];
    }

    return { terms, r, z };
  };

  const byQr = (rows: Int32Array): Triangle => {
    const drawn = new Float64Array(n * terms);

    for (const [i, row] of rows.entries()) drawn.set(phi.subarray(row * terms, (row + 1) * terms), i * terms);

    return triangleOf(drawn, terms, ys.map((y) => Float64Array.from(rows, (i) => y[i])));
  };

  /** S1, ST and Sh of every input, from coefficients. */
  const indices = (c: Float64Array): Float64Array => {
    const out = new Float64Array(3 * D);
    let sum = 0;

    for (let t = 1; t < terms; t++) sum += c[t] ** 2;

    for (let t = 1; t < terms; t++) {
      const share = c[t] ** 2 / sum;

      for (const d of active[t]) {
        if (active[t].length === 1) out[d] += share;
        out[D + d] += share;
        out[2 * D + d] += share / active[t].length;
      }
    }

    return out;
  };

  const totals = (c: Float64Array) => indices(c).subarray(D, 2 * D);

  /** The indices of every output, for one set of rows: outputs × (S1, ST, Sh) × inputs. */
  const fit = (rows: Int32Array): Float64Array => {
    const out = new Float64Array(ys.length * 3 * D).fill(NaN);
    const found = solveRidge(whitened(countRows(rows, n)) ?? byQr(rows));

    for (const [o, y] of ys.entries()) {
      // Equal outputs have no variance to share out. The fit would divide rounding errors.
      if (rows.every((i) => y[i] === y[rows[0]])) continue;
      out.set(indices(found.coefficients[o]), o * 3 * D);

      if (
        found.pivotShare < NEAR_SINGULAR ||
        // The exact test costs as much as the fit, so a bound goes first.
        (ridgeShift(found, o, totals) > RIDGE_SENSITIVITY / 10 && ridgeSensitivity(found, o, totals) > RIDGE_SENSITIVITY)
      ) weakDraws[o]++;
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
    weakDraws: weakDraws[q],
    droppedDraws: INDICES.reduce((a, k) => a + dropped[`${k} ${q}`], 0),
  }));
}
