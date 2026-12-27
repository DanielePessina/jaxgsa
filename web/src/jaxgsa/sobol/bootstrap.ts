/** Intervals of the Sobol indices. A resample draws base points, with all their runs. */

import { bootstrap, countRows, type BootstrapOptions, type Intervals } from "../bootstrap";

export function bootstrapSobol(y: Float64Array, nParams: number, expandedToUnique: Int32Array | undefined, options: BootstrapOptions): Intervals<"S1" | "ST"> {
  const D = nParams;
  const step = D + 2;
  const expanded = expandedToUnique ? Float64Array.from(expandedToUnique, (at) => y[at]) : y;
  const n = expanded.length / step;

  // `_standardize_outputs`: over the full sample, once for all resamples.
  let mean = 0;

  for (const v of expanded) mean += v / expanded.length;

  let variance = 0;

  for (const v of expanded) variance += (v - mean) ** 2 / expanded.length;
  let scale = variance > 0 ? Math.sqrt(variance) : 1;

  if (variance > 0 && variance <= 1e-20 * mean * mean) {
    let lowest = expanded[0];
    let highest = expanded[0];

    for (const v of expanded) {
      if (v < lowest) lowest = v;

      if (v > highest) highest = v;
    }

    if (lowest === highest) scale = 1;
  }

  const a = new Float64Array(n);
  const b = new Float64Array(n);
  // The two products of the Saltelli and Jansen estimators, per base point and input.
  const first = new Float64Array(n * D);
  const total = new Float64Array(n * D);

  for (let i = 0; i < n; i++) {
    a[i] = (expanded[i * step] - mean) / scale;
    b[i] = (expanded[i * step + D + 1] - mean) / scale;

    for (let d = 0; d < D; d++) {
      const ab = (expanded[i * step + 1 + d] - mean) / scale;
      first[i * D + d] = b[i] * (ab - a[i]);
      total[i * D + d] = 0.5 * (a[i] - ab) ** 2;
    }
  }

  return bootstrap(["S1", "ST"], n, D, options, (rows) => {
    const counts = countRows(rows, n);
    const S1 = new Float64Array(D);
    const ST = new Float64Array(D);
    let center = 0;

    for (let i = 0; i < n; i++) {
      const c = counts[i];

      if (c === 0) continue;
      center += (c * (a[i] + b[i])) / (2 * n);

      for (let d = 0; d < D; d++) {
        S1[d] += c * first[i * D + d];
        ST[d] += c * total[i * D + d];
      }
    }

    let pooled = 0;

    for (let i = 0; i < n; i++) pooled += counts[i] * ((a[i] - center) ** 2 + (b[i] - center) ** 2);

    // Equal outputs have no variance to share out. Compare the drawn values
    // themselves; the first drawn row usually differs and ends the test at once.
    let equal = true;
    let firstRow = -1;

    for (let i = 0; i < n; i++) {
      if (counts[i] === 0) continue;

      if (firstRow < 0) {
        firstRow = i;

        if (a[i] !== b[i]) {
          equal = false;
          break;
        }
      } else if (a[i] !== a[firstRow] || b[i] !== a[firstRow]) {
        equal = false;
        break;
      }
    }

    const perPoint = equal || !(pooled > 0) ? NaN : 2 / pooled;

    for (let d = 0; d < D; d++) {
      S1[d] *= perPoint;
      ST[d] *= perPoint;
    }

    return { S1, ST };
  });
}
