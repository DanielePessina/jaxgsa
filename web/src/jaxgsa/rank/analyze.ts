/**
 * Rank port: first-order Sobol indices from the order of the rows.
 *
 * Port of `src/jaxgsa/rank/_analyze.py`. The rows are sorted by one input, and each output is multiplied
 * with the next one in that order. The last pairs with the first. When the input sets the output, neighbours
 * have similar outputs and the sum of these products is large. S1 is that sum over the sum of squares.
 */

import { rowSorter } from "@/jaxgsa/order";
import type { ProblemSpec } from "@/jaxgsa/sampling";

/** Sorts the table once, and returns the function that gives S1 of any of its rows. A row must not come twice. */
export function rankOf(problem: ProblemSpec, x: Float64Array, y: Float64Array): (rows: Int32Array) => { S1: Float64Array } {
  const D = problem.names.length;
  const n = y.length;

  if (x.length !== n * D) throw new Error(`rank: x has ${x.length / D} rows but y has ${n} values`);

  if (n < 3) throw new Error(`rank: at least 3 rows are required, got ${n}`);

  if (problem.marginals.some((m) => m.kind === "categorical")) throw new Error("rank: categorical inputs are not supported");
  const order = rowSorter(x, D, n);
  const centred = new Float64Array(n);

  return (rows) => {
    const m = rows.length;
    const S1 = new Float64Array(D).fill(NaN);

    for (const row of rows) centred[row] = y[row];

    // The second pass removes the rounding error of the first mean.
    for (let pass = 0; pass < 2; pass++) {
      let mean = 0;

      for (const row of rows) mean += centred[row] / m;

      for (const row of rows) centred[row] -= mean;
    }

    let total = 0;

    for (const row of rows) total += centred[row] ** 2;

    if (rows.every((row) => y[row] === y[rows[0]]) || total / m < 2 ** -1022) return { S1 };

    for (let d = 0; d < D; d++) {
      const sorted = order(rows, d);
      let sum = 0;

      for (let i = 0, last = centred[sorted[m - 1]]; i < m; i++) {
        const value = centred[sorted[i]];
        sum += last * value;
        last = value;
      }

      S1[d] = sum / total;
    }

    return { S1 };
  };
}

/** S1 of a scalar output. `x` is (N, D) row by row. Mirrors `jaxgsa.rank.analyze`. */
export function analyzeRank(problem: ProblemSpec, x: Float64Array, y: Float64Array): { S1: Float64Array } {
  return rankOf(problem, x, y)(Int32Array.from(y, (_, i) => i));
}
