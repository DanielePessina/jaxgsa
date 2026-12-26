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

    if (!(variance > 0)) {
      variance = NaN;
    } else if (variance <= 1e-20 * mean * mean) {
      let least = Infinity;
      let most = -Infinity;

      for (let i = 0; i < n; i++) {
        if (counts[i] === 0) continue;
        least = Math.min(least, joint[i]);
        most = Math.max(most, joint[i]);
      }

      if (least === most) variance = NaN;
    }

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
