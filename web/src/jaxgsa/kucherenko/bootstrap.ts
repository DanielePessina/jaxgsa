/** Intervals of the Kucherenko indices. A resample draws base points, the same ones in every block. */

import { bootstrap, countRows, type BootstrapOptions, type Intervals } from "../bootstrap";

export function bootstrapKucherenko(y: Float64Array, nParams: number, options: BootstrapOptions): Intervals<"S1" | "ST"> {
  const D = nParams;
  const n = y.length / (2 * D + 1);
  const joint = y.subarray(0, n);

  return bootstrap(["S1", "ST"], n, D, options, (rows) => {
    const counts = countRows(rows, n);
    const S1 = new Float64Array(D);
    const ST = new Float64Array(D);
    let mean = 0;

    for (let i = 0; i < n; i++) {
      if (counts[i] === 0) continue;
      mean += (counts[i] * joint[i]) / n;
    }

    let variance = 0;

    for (let i = 0; i < n; i++) variance += (counts[i] * (joint[i] - mean) ** 2) / n;

    // Equal outputs have no variance to share out. Compare the drawn values
    // themselves: rounding can leave a small variance. The test ends at the
    // first drawn value that differs.
    const firstRow = counts.findIndex((c) => c > 0);

    if (!(variance > 0) || joint.every((v, i) => counts[i] === 0 || v === joint[firstRow])) variance = NaN;

    for (let d = 0; d < D; d++) {
      const first = (1 + d) * n;
      const total = (1 + D + d) * n;
      let firstMean = 0;

      for (let i = 0; i < n; i++) firstMean += (counts[i] * y[first + i]) / n;
      let shared = 0;
      let change = 0;

      for (let i = 0; i < n; i++) {
        shared += counts[i] * (joint[i] - mean) * (y[first + i] - firstMean);
        change += counts[i] * (joint[i] - y[total + i]) ** 2;
      }

      S1[d] = shared / n / variance;
      ST[d] = change / (2 * n) / variance;
    }

    return { S1, ST };
  });
}
