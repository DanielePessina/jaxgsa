/**
 * Intervals of the Borgonovo delta and the given-data S1. A resample draws rows
 * and gets classes, bandwidths and densities of its own. The output grid stays
 * that of the full sample. There is no bias correction, which is the default of
 * the Python package. So the interval may lie beside the point estimate.
 */

import { bootstrap, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { ProblemSpec } from "../sampling";
import { analyzeBorgonovo, DEFAULT_GRID_SIZE, DEGENERATE_BW_FRACTION, DEGENERATE_BW_TOL, kdeBandwidth, negligibleVariance, plischkeNClasses, scaleAndCentre } from "./analyze";

const SQRT_2PI = Math.sqrt(2 * Math.PI);

/** A Gaussian term below this share of its peak does not change a sum of doubles. */
const SMALLEST = 1e-18;

/**
 * Add the Gaussian of every value to `density`, on the grid `start + g * step`.
 * From one grid point to the next a Gaussian changes by a factor, and that factor
 * by a constant one. So each value needs a few exponentials, not one per point.
 */
function addDensity(density: Float64Array, values: Float64Array, from: number, to: number, h: number, start: number, step: number): void {
  const last = density.length - 1;
  const scale = 1 / ((to - from) * h * SQRT_2PI);
  const s = step / h;
  const bend = Math.exp(-s * s);

  for (let i = from; i < to; i++) {
    const at = Math.min(last, Math.max(0, Math.round((values[i] - start) / step)));
    const u = (start + at * step - values[i]) / h;
    const peak = scale * Math.exp(-0.5 * u * u);
    const least = scale * SMALLEST;

    for (let g = at, term = peak, factor = Math.exp(-u * s - 0.5 * s * s); g <= last && term > least; g++) {
      density[g] += term;
      term *= factor;
      factor *= bend;
    }

    for (let g = at - 1, factor = Math.exp(u * s - 0.5 * s * s), term = peak * factor; g >= 0 && term > least; g--) {
      density[g] += term;
      factor *= bend;
      term *= factor;
    }
  }
}

export function bootstrapBorgonovo(problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions): Intervals<"delta" | "S1"> {
  const D = problem.names.length;
  const n = y.length;
  const point = analyzeBorgonovo(problem, x, y);

  if (negligibleVariance(y)) {
    const empty = () => ({ low: new Float64Array(D), high: new Float64Array(D) });

    return { conf: { delta: empty(), S1: empty() }, droppedDraws: 0 };
  }

  const plain = scaleAndCentre(y);
  const classes = plischkeNClasses(n);
  const edges = Array.from({ length: classes + 1 }, (_, m) => Math.floor((m / classes) * n));
  let least = Infinity;
  let most = -Infinity;

  for (const v of plain) {
    least = Math.min(least, v);
    most = Math.max(most, v);
  }

  const step = (most - least) / (DEFAULT_GRID_SIZE - 1);

  // The place of every row in the order of each input. Equal values share a place.
  const places = Array.from({ length: D }, (_, d) => {
    const order = Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a * D + d] - x[b * D + d]);
    const place = new Int32Array(n);

    for (let i = 1; i < n; i++) place[order[i]] = place[order[i - 1]] + (x[order[i] * D + d] === x[order[i - 1] * D + d] ? 0 : 1);

    return { place, count: place[order[n - 1]] + 1 };
  });

  const own = new Float64Array(n);
  const sorted = new Float64Array(n);
  const all = new Float64Array(DEFAULT_GRID_SIZE);
  const inClass = new Float64Array(DEFAULT_GRID_SIZE);
  const next = new Int32Array(n + 1);

  return bootstrap(["delta", "S1"], n, D, options, (rows) => {
    let mean = 0;

    for (let i = 0; i < n; i++) {
      own[i] = plain[rows[i]];
      mean += own[i] / n;
    }

    // Equal outputs say nothing about the inputs. Python uses the point estimate for such a draw.
    if (own.every((v) => v === own[0])) return point;
    let squares = 0;

    for (const v of own) squares += (v - mean) ** 2;
    const h = kdeBandwidth(n, Math.sqrt(squares / (n - 1)), null);
    const floor = Math.max(DEGENERATE_BW_FRACTION * h, step);
    all.fill(0);
    addDensity(all, own, 0, n, h, least, step);
    const delta = new Float64Array(D);
    const S1 = new Float64Array(D);

    for (const [d, { place, count }] of places.entries()) {
      if (count === 1) continue;
      // A counting sort by place. It keeps the drawn order of equal values.
      next.fill(0);

      for (const row of rows) next[place[row] + 1]++;

      for (let p = 1; p <= count; p++) next[p] += next[p - 1];

      for (let i = 0; i < n; i++) sorted[next[place[rows[i]]]++] = own[i];

      for (let m = 0; m < classes; m++) {
        const from = edges[m];
        const to = edges[m + 1];
        const size = to - from;

        if (size === 0) continue;
        let classMean = 0;
        let classSquares = 0;

        for (let i = from; i < to; i++) classMean += sorted[i] / size;

        for (let i = from; i < to; i++) classSquares += (sorted[i] - classMean) ** 2;
        const narrow = kdeBandwidth(size, Math.sqrt(classSquares / Math.max(size - 1, 1)), null);
        inClass.fill(0);
        addDensity(inClass, sorted, from, to, narrow < DEGENERATE_BW_TOL * h ? floor : narrow, least, step);
        let area = -0.5 * (Math.abs(all[0] - inClass[0]) + Math.abs(all[DEFAULT_GRID_SIZE - 1] - inClass[DEFAULT_GRID_SIZE - 1]));

        for (let g = 0; g < DEFAULT_GRID_SIZE; g++) area += Math.abs(all[g] - inClass[g]);
        delta[d] += (size / (2 * n)) * area * step;
        S1[d] += (size / squares) * (classMean - mean) ** 2;
      }
    }

    return { delta, S1 };
  });
}
