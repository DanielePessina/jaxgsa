/**
 * Intervals of the PAWN index. A resample draws rows. The bins stay those of the
 * full sample. The draws of an input are moved so that their mean is the point
 * estimate, as in Python: the resampling adds noise to the Kolmogorov-Smirnov
 * distance, and the noise only pushes it up.
 */

import { bootstrap, countRows, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { ProblemSpec } from "../sampling";
import { aggregate, analyzePawn, binRows, type PawnOptions } from "./analyze";

export function bootstrapPawn(
  problem: ProblemSpec,
  x: Float64Array,
  y: Float64Array,
  bootstrapOptions: BootstrapOptions,
  options: PawnOptions = {},
): Intervals<"pawn"> {
  const D = problem.names.length;
  const n = y.length;
  const { nClasses = 10, statistic = "median" } = options;
  const bins = binRows(problem, x, nClasses);
  const order = Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => y[a] - y[b]);
  // The rows of one output value lie together. `ends[g]` is one past the last row of group g.
  const ends: number[] = [];

  for (let i = 1; i <= n; i++) if (i === n || y[order[i]] !== y[order[i - 1]]) ends.push(i);

  const share = new Float64Array(ends.length + 1);
  const inBin = new Float64Array(nClasses);
  const below = new Float64Array(nClasses);

  return bootstrap(
    ["pawn"],
    n,
    D,
    bootstrapOptions,
    (rows) => {
      const counts = countRows(rows, n);
      const ks = new Float64Array(D * nClasses);
      let seen = 0;

      for (let g = 0, i = 0; g < ends.length; g++) {
        for (; i < ends[g]; i++) seen += counts[order[i]];
        share[g + 1] = seen / n;
      }

      for (let d = 0; d < D; d++) {
        inBin.fill(0);
        below.fill(0);

        for (let i = 0; i < n; i++) if (bins[i * D + d] >= 0) inBin[bins[i * D + d]] += counts[i];

        // The share of a bin only moves at its own rows. So the distance is
        // largest just before one of them, or at it.
        const compare = (from: number, to: number, all: number) => {
          for (let i = from; i < to; i++) {
            const bin = bins[order[i] * D + d];

            if (bin < 0 || counts[order[i]] === 0) continue;
            const gap = Math.abs(all - below[bin] / inBin[bin]);

            if (gap > ks[d * nClasses + bin]) ks[d * nClasses + bin] = gap;
          }
        };

        for (let g = 0, from = 0; g < ends.length; from = ends[g++]) {
          compare(from, ends[g], share[g]);

          for (let i = from; i < ends[g]; i++) if (bins[order[i] * D + d] >= 0) below[bins[order[i] * D + d]] += counts[order[i]];

          compare(from, ends[g], share[g + 1]);
        }

        for (let bin = 0; bin < nClasses; bin++) if (inBin[bin] < 2) ks[d * nClasses + bin] = NaN;
      }

      return { pawn: aggregate(ks, D, nClasses, statistic) };
    },
    { pawn: analyzePawn(problem, x, y, options).pawn },
  );
}
