/**
 * Optimal transport port (scalar output): how far the output distribution moves
 * when an input is known.
 *
 * Port of `mode="univariate"` in `src/jaxgsa/optimal_transport/_analyze.py`. The
 * rows of an input are cut into classes with equal numbers of rows. In one
 * dimension the cheapest plan joins equal quantiles, so the cost of a class
 * follows from sorted values and no solver runs. The cost splits exactly into
 * the squared shift of the class mean (advective) and the rest (diffusive).
 *
 * The resamples of the bootstrap use the same code as the estimate, so the
 * output is sorted only once.
 */

import { extent, powerOfTwoScale, varianceState } from "@/jaxgsa/moments";
import type { ProblemSpec } from "@/jaxgsa/sampling";

const MAX_CLASSES = 25;

export interface OptimalTransportIndices {
  /** The whole index: `advective` plus `diffusive`. */
  ot: Float64Array;
  /** The part of a shift of the mean. */
  advective: Float64Array;
  /** The part of a change of the spread or the shape. */
  diffusive: Float64Array;
  /** Given-data first-order Sobol index. */
  S1: Float64Array;
}

/**
 * The mean of the sorted sample over each of `size` equal shares of its mass, and
 * the cost of joining every share to its own mean (`_slot_tables`). The lengths
 * are in units of 1 / (n * size): a value has the length `size`, a share has `n`.
 */
function shares(sorted: Float64Array, size: number) {
  const n = sorted.length;
  const centres = new Float64Array(size);
  let cost = 0;

  for (let k = 0; k < size; k++) {
    const [from, to] = [k * n, (k + 1) * n];
    const [first, stop] = [Math.floor(from / size), Math.ceil(to / size)];
    const overlap = (i: number) => Math.min((i + 1) * size, to) - Math.max(i * size, from);
    let centre = 0;

    for (let i = first; i < stop; i++) centre += overlap(i) * (sorted[i] - sorted[first]);
    centre = sorted[first] + centre / n;

    for (let i = first; i < stop; i++) cost += overlap(i) * (sorted[i] - centre) ** 2;
    centres[k] = centre;
  }

  return { centres, cost: cost / (n * size) };
}

/** No index moves: the result for a constant output. */
export const stillIndices = (D: number): OptimalTransportIndices => ({ ot: new Float64Array(D), advective: new Float64Array(D), diffusive: new Float64Array(D), S1: new Float64Array(D) });

/**
 * The classes of each input: equal numbers of rows in ascending order. `order(rows, d)` sorts `n` drawn
 * rows by input `d`, and class c has the places `starts[c]` to `starts[c + 1]`. The array is used again.
 */
export function classesOf(problem: ProblemSpec, x: Float64Array, n: number) {
  const D = problem.names.length;

  if (x.length !== n * D) throw new Error(`optimal transport: x has ${x.length / D} rows but y has ${n} values`);

  if (n < 4) throw new Error(`optimal transport: at least 4 rows are required, got ${n}`);

  if (problem.marginals.some((m) => m.kind === "categorical")) throw new Error("optimal transport: categorical inputs are not supported");
  const classes = Math.min(MAX_CLASSES, Math.floor(n / 2));
  const starts = Array.from({ length: classes + 1 }, (_, c) => Math.floor((c * n) / classes));
  const sizes = starts.slice(1).map((to, c) => to - starts[c]);

  // The place of every row in the order of each input. Equal values share a place.
  const places = Array.from({ length: D }, (_, d) => {
    const order = Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a * D + d] - x[b * D + d]);
    const place = new Int32Array(n);

    for (let i = 1; i < n; i++) place[order[i]] = place[order[i - 1]] + (x[order[i] * D + d] === x[order[i - 1] * D + d] ? 0 : 1);

    return place;
  });

  const next = new Int32Array(n + 1);
  const drawn = new Int32Array(n);

  const order = (rows: Int32Array, d: number) => {
    // A counting sort by place. It keeps the drawn order of equal values.
    const place = places[d];
    next.fill(0);

    for (const row of rows) next[place[row] + 1]++;

    for (let p = 0; p < n; p++) next[p + 1] += next[p];

    for (const row of rows) drawn[next[place[row]]++] = row;

    return drawn;
  };

  return { classes, starts, sizes, order };
}

/** Sorts the table once, and returns the function that gives the indices of any `n` of its rows. */
export function transportOf(problem: ProblemSpec, x: Float64Array, y: Float64Array): (rows: Int32Array) => OptimalTransportIndices {
  const D = problem.names.length;
  const n = y.length;

  const { classes, starts, sizes, order } = classesOf(problem, x, n);

  // A constant output does not move, so every index is 0.
  if (varianceState(y)) return () => stillIndices(D);
  // The indices do not depend on the scale or the shift. A power of 2 keeps the squares finite.
  const scale = powerOfTwoScale(...extent(y));
  const middle = y.reduce((sum, v) => sum + (v * scale) / n, 0);
  const plain = y.map((v) => v * scale - middle);
  const byOutput = Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => plain[a] - plain[b]);

  // The copies of row i in a resample have the numbers copies[i] to copies[i + 1].
  const copies = new Int32Array(n + 1);
  const sorted = new Float64Array(n);
  const copyOf = new Int32Array(n);
  const next = new Int32Array(n + 1);
  const classOf = new Int32Array(n);
  const seen = new Int32Array(classes);
  const gaps = new Float64Array(classes);
  const sums = new Float64Array(classes);

  return (rows) => {
    copies.fill(0);

    for (const row of rows) copies[row + 1]++;

    for (let i = 0; i < n; i++) copies[i + 1] += copies[i];

    for (let i = 0, at = 0; i < n; i++) {
      for (let c = copies[byOutput[i]]; c < copies[byOutput[i] + 1]; c++) {
        sorted[at] = plain[byOutput[i]];
        copyOf[at++] = c;
      }
    }

    const out = stillIndices(D);

    if (sorted[0] === sorted[n - 1]) return out;
    const mean = sorted.reduce((a, v) => a + v, 0) / n;
    const spread = (2 * sorted.reduce((a, v) => a + (v - mean) ** 2, 0)) / (n - 1);
    // The class sizes differ by one at most, so there are at most two tables.
    const tables = new Map([...new Set(sizes)].map((size) => [size, shares(sorted, size)]));
    const own = sizes.map((size) => tables.get(size) ?? shares(sorted, size));

    for (let d = 0; d < D; d++) {
      const drawn = order(rows, d);
      next.set(copies);

      for (let c = 0; c < classes; c++) for (let i = starts[c]; i < starts[c + 1]; i++) classOf[next[drawn[i]]++] = c;
      seen.fill(0);
      gaps.fill(0);
      sums.fill(0);

      // The members of every class come up in ascending order.
      for (let i = 0; i < n; i++) {
        const c = classOf[copyOf[i]];
        gaps[c] += (sorted[i] - own[c].centres[seen[c]++]) ** 2;
        sums[c] += sorted[i];
      }

      for (let c = 0; c < classes; c++) {
        const cost = own[c].cost + gaps[c] / sizes[c];
        const shift = (sums[c] / sizes[c] - mean) ** 2;
        const weight = sizes[c] / n / spread;
        out.ot[d] += weight * cost;
        out.advective[d] += weight * shift;
        // Rounding can take the difference below zero.
        out.diffusive[d] += weight * Math.max(cost - shift, 0);
      }

      // S1 divides by the variance with n and not n - 1.
      out.S1[d] = ((2 * n) / (n - 1)) * out.advective[d];
    }

    return out;
  };
}

/** The indices of a scalar output. `x` is (N, D) row by row. Mirrors `jaxgsa.optimal_transport.analyze` with its defaults. */
export function analyzeOptimalTransport(problem: ProblemSpec, x: Float64Array, y: Float64Array): OptimalTransportIndices {
  return transportOf(problem, x, y)(Int32Array.from(y, (_, i) => i));
}
