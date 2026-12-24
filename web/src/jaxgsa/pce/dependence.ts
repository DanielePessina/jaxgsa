/**
 * Inputs that a polynomial fit cannot tell apart: port of
 * `check_degenerate_inputs` and `_linear_dependence` in
 * `src/jaxgsa/_core/fit_quality.py`.
 */

import { solveTriangle, triangleOf } from "./leastSquares";

const FACTOR = 100;

const CAP = 1e-3;

/** The first input that is constant, or that is a linear combination of inputs before it. `from` names those. */
export function findDependentInput(x: Float64Array, names: string[]): { name: string; from: string[] } | null {
  const D = names.length;
  const n = x.length / D;
  const scaled = new Float64Array(x.length);
  /** Size of the values next to their spread. It says how much rounding to expect. */
  const offset = new Float64Array(D);

  for (let j = 0; j < D; j++) {
    let mean = 0;
    let least = Infinity;
    let most = -Infinity;

    for (let i = 0; i < n; i++) {
      const v = x[i * D + j];
      mean += v / n;
      least = Math.min(least, v);
      most = Math.max(most, v);
    }

    if (least === most) return { name: names[j], from: [] };
    let spread = 0;
    let size = 0;

    for (let i = 0; i < n; i++) {
      spread += (x[i * D + j] - mean) ** 2 / n;
      size += x[i * D + j] ** 2 / n;
    }

    for (let i = 0; i < n; i++) scaled[i * D + j] = (x[i * D + j] - mean) / Math.sqrt(spread);
    offset[j] = Math.sqrt(size / spread);
  }

  if (D < 2 || n <= D) return null;
  const { r } = triangleOf(scaled, D, []);

  for (let j = 1; j < D; j++) {
    if (Math.abs(r[j][j]) / Math.sqrt(n) >= Math.min(FACTOR * Number.EPSILON * offset[j], CAP)) continue;
    const weights = solveTriangle({ terms: j, r, z: [] }, r[j].slice(0, j));

    return { name: names[j], from: names.slice(0, j).filter((_, i) => Math.abs(weights[i]) > 1e-4) };
  }

  return null;
}
