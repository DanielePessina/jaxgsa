/**
 * The two parts of VKOGA that an engine computes: the search over kernel widths and ridges, and the fit.
 *
 * Port of `src/jaxgsa/vkoga/_engine.py` for one output. A matrix is one array, row by row. The inputs
 * come one after the other, on the unit interval.
 */

import { CENTRES, FOLDS, rowProducts, TOL_POWER, TOL_RESIDUAL, type KernelFitter } from "../../../../engines/rust/web/src/kernelSurrogate";
import { dot } from "@/jaxgsa/hdmr/matrix";

/** `_JITTER`: a small addition to the ridge that keeps the solve stable. */
const JITTER = 1e-8;

/** The rows of the centres, and row by row the Newton basis at all `n` points: function `k` is 0 at the centres before `k`. */
interface Basis {
  picks: number[];
  values: Float64Array;
}

/** Take the products of `count` rows of `rows` with their `weights` from `to`, for the points from `start` on. */
function subtractRows(to: Float64Array, rows: Float64Array, count: number, weights: Float64Array, start = 0): void {
  const n = to.length;
  let k = 0;

  // Four rows at a time read and write `to` only once for all four.
  for (; k + 3 < count; k += 4) {
    const [a, b, c, d] = [k * n, (k + 1) * n, (k + 2) * n, (k + 3) * n];
    const [wa, wb, wc, wd] = [weights[k], weights[k + 1], weights[k + 2], weights[k + 3]];

    for (let i = start; i < n; i++) to[i] -= wa * rows[a + i] + wb * rows[b + i] + wc * rows[c + i] + wd * rows[d + i];
  }

  for (; k < count; k++) for (let i = start; i < n; i++) to[i] -= weights[k] * rows[k * n + i];
}

/** Put a centre at the point that the centres so far describe worst, again and again. Only the first `train` points can be centres. */
function greedy(x: Float64Array, y: Float64Array, train: number, gamma: number): Basis {
  const n = y.length;
  const values = new Float64Array(Math.min(CENTRES, n) * n);
  const picks: number[] = [];
  const residual = y.slice(0, train);
  const goal = TOL_RESIDUAL * Math.sqrt(dot(residual, 0, residual, 0, train));
  const used = new Float64Array(train);
  const open = new Uint8Array(train).fill(1);
  const at = new Float64Array(CENTRES);

  for (let m = 0; m < Math.min(CENTRES, n) && Math.sqrt(dot(residual, 0, residual, 0, train)) > goal; m++) {
    let pick = -1;

    for (let i = 0; i < train; i++) if (open[i] === 1 && (pick < 0 || used[i] < used[pick])) pick = i;

    if (pick < 0 || Math.sqrt(Math.max(1 - used[pick], 0)) <= TOL_POWER) break;
    const root = Math.sqrt(Math.max(1 - used[pick], Number.EPSILON));
    const fresh = values.subarray(m * n, (m + 1) * n);

    for (let j = 0; j < x.length; j += n) {
      const centre = x[j + pick];

      for (let i = 0; i < n; i++) fresh[i] += (x[j + i] - centre) ** 2;
    }

    for (let i = 0; i < n; i++) {
      // A copy of a centre cannot be one too.
      if (fresh[i] === 0 && i < train) open[i] = 0;
      fresh[i] = Math.exp(-gamma * fresh[i]);
    }

    for (let k = 0; k < m; k++) at[k] = values[k * n + pick];
    subtractRows(fresh, values, m, at);

    for (let i = 0; i < n; i++) fresh[i] /= root;
    fresh[pick] = root;
    const step = residual[pick] / root;

    for (let i = 0; i < train; i++) {
      residual[i] -= step * fresh[i];
      used[i] += fresh[i] ** 2;
    }

    picks.push(pick);
  }

  return { picks, values };
}

/**
 * Prepare the fit in the basis. The result gives the coefficients for a ridge.
 *
 * Every ridge adds a constant to the diagonal of the same matrix. So the matrix is turned once into
 * one with a diagonal and a line next to it (Householder), and then a ridge costs almost nothing.
 */
function ridgeSolver({ picks: { length: m }, values }: Basis, y: Float64Array, train: number): (ridge: number) => Float64Array {
  const n = y.length;
  const a = new Float64Array(m * m);
  const right = new Float64Array(m);
  let trace = 0;

  for (let k = 0; k < m; k++) {
    rowProducts(values, n, values.subarray(k * n, k * n + train), a.subarray(k * m, k * (m + 1) + 1));
    right[k] = dot(values, k * n, y, 0, train);
    trace += a[k * (m + 1)];
  }

  // `beside[i]` links `i` with `i - 1`. Row `i` of `a` then holds the mirror that made it, with half its square in `halves`.
  const [beside, halves] = [new Float64Array(m), new Float64Array(m)];

  for (let i = m - 1; i > 0; i--) {
    const v = a.subarray(i * m, i * m + i);
    const size = Math.sqrt(dot(v, 0, v, 0, i));

    if (size === 0) continue;
    beside[i] = v[i - 1] > 0 ? -size : size;
    v[i - 1] -= beside[i];
    const half = dot(v, 0, v, 0, i) / 2;
    halves[i] = half;
    const w = new Float64Array(i);

    // Only the lower half of `a` is up to date, so each row counts twice: along it and down it.
    for (let k = 0; k < i; k++) {
      const row = k * m;
      const vk = v[k];
      let sum = a[row + k] * vk;

      for (let l = 0; l < k; l++) {
        sum += a[row + l] * v[l];
        w[l] += a[row + l] * vk;
      }

      w[k] += sum;
    }

    const along = dot(v, 0, w, 0, i) / (2 * half * half);

    for (let k = 0; k < i; k++) w[k] = w[k] / half - along * v[k];

    for (let k = 0; k < i; k++) {
      const row = k * m;
      const [vk, wk] = [v[k], w[k]];

      for (let l = 0; l <= k; l++) a[row + l] -= vk * w[l] + wk * v[l];
    }

    mirror(right, v, half);
  }

  return (ridge) => {
    const found = right.slice();
    const shift = ridge + JITTER * (trace / m + ridge);
    const diagonal = Float64Array.from({ length: m }, (_, i) => a[i * (m + 1)] + shift);

    for (let i = 1; i < m; i++) {
      const share = beside[i] / diagonal[i - 1];
      diagonal[i] -= share * beside[i];
      found[i] -= share * found[i - 1];
    }

    for (let i = m - 1; i >= 0; i--) found[i] = (found[i] - (i + 1 < m ? beside[i + 1] * found[i + 1] : 0)) / diagonal[i];

    for (let i = 1; i < m; i++) if (halves[i] > 0) mirror(found, a.subarray(i * m, i * m + i), halves[i]);

    return found;
  };
}

/** Turn the first numbers of `to` over the plane across `v`, whose square is twice `half`. */
function mirror(to: Float64Array, v: Float64Array, half: number): void {
  const along = dot(v, 0, to, 0, v.length) / half;

  for (let k = 0; k < v.length; k++) to[k] -= along * v[k];
}

export const kernelFitter: KernelFitter = {
  crossValidate: (x, y, fold, gammas, ridges) => {
    const [n, d] = [y.length, x.length / y.length];
    const errors = new Float64Array(gammas.length * FOLDS * ridges.length);

    for (let f = 0; f < FOLDS; f++) {
      const rows = Array.from(fold.keys());
      // The rows of the fit first, then the held-out ones.
      const order = [...rows.filter((i) => fold[i] !== f), ...rows.filter((i) => fold[i] === f)];
      const train = rows.filter((i) => fold[i] !== f).length;
      const own = Float64Array.from(order, (i) => y[i]);
      const points = new Float64Array(n * d);

      for (let j = 0; j < d; j++) for (let i = 0; i < n; i++) points[j * n + i] = x[j * n + order[i]];

      for (const [g, gamma] of gammas.entries()) {
        const basis = greedy(points, own, train, gamma);
        const coefficients = ridgeSolver(basis, own, train);

        for (const [r, ridge] of ridges.entries()) {
          const left = own.slice();
          subtractRows(left, basis.values, basis.picks.length, coefficients(ridge), train);
          errors[(g * FOLDS + f) * ridges.length + r] = dot(left, train, left, train, n - train);
        }
      }
    }

    return errors;
  },
  fit: (x, y, gamma, ridge) => {
    const n = y.length;
    const basis = greedy(x, y, n, gamma);
    const { picks } = basis;
    const coefficients = ridgeSolver(basis, y, n)(ridge);

    // From the basis functions back to the bumps: function `k` holds only the bumps up to `k`.
    for (let k = picks.length - 1; k >= 0; k--) {
      for (let l = k + 1; l < picks.length; l++) coefficients[k] -= basis.values[k * n + picks[l]] * coefficients[l];
      coefficients[k] /= basis.values[k * n + picks[k]];
    }

    return { picks: Int32Array.from(picks), coefficients };
  },
};
