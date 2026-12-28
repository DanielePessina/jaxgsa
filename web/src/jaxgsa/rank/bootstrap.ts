/**
 * Intervals of the rank indices, by the rules of `_subsample_draws` and `_hull` in Python. A row that is
 * there twice would pair with itself, so a resample keeps 80% of the rows, all different.
 */

import { bootstrap, generator, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { ProblemSpec } from "../sampling";
import { rankOf } from "./analyze";

/** Draws `m` different rows of `n`: the first places of a random order. */
function subsamples(seed: number, n: number, m: number): () => Int32Array {
  const next = generator(seed);
  const all = Int32Array.from({ length: n }, (_, i) => i);

  return () => {
    for (let k = 0; k < m; k++) {
      const at = k + Math.floor((next() / 4294967296) * (n - k));
      [all[k], all[at]] = [all[at], all[k]];
    }

    return all.subarray(0, m);
  };
}

export function bootstrapRank(problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions): Intervals<"S1"> {
  const D = problem.names.length;
  const n = y.length;
  const indices = rankOf(problem, x, y);
  const { S1 } = indices(Int32Array.from(y, (_, i) => i));
  const m = Math.min(Math.max(Math.floor(0.8 * n), 2), n - 1);
  const sums = new Float64Array(D);
  const counts = new Float64Array(D);

  const { conf, droppedDraws } = bootstrap(["S1"], n, D, { ...options, rows: options.rows ?? subsamples(options.seed, n, m) }, (rows) => {
    const draw = indices(rows);

    draw.S1.forEach((v, d) => {
      if (Number.isNaN(v)) return;
      sums[d] += v;
      counts[d]++;
    });

    return draw;
  });

  const { low, high } = conf.S1;
  // A subsample spreads less than a new table would.
  const scale = Math.sqrt(m / (n - m));

  for (let d = 0; d < D; d++) {
    const mean = sums[d] / counts[d];
    // A smaller sample has a larger bias, so the gap to the mean of the draws measures it. The interval
    // covers the one around the estimate and the one around the estimate without its bias.
    const bias = ((mean - S1[d]) * m) / (n - m);
    low[d] = S1[d] + scale * (low[d] - mean) - Math.max(bias, 0);
    high[d] = S1[d] + scale * (high[d] - mean) - Math.min(bias, 0);
  }

  return { conf, droppedDraws };
}
