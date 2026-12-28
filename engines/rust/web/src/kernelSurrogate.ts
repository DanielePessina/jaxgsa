/**
 * VKOGA (vectorial kernel orthogonal greedy algorithm) on one output, for independent inputs: a
 * smooth function made of Gaussian bumps, and its S1 and ST. An engine gives the cross-validation
 * and the fit. The rest is here, for the Rust engine and for the JAX engine of the studio.
 *
 * jaxgsa takes S1 and ST from random points. Here the independent inputs help. The mean of a bump
 * over an input is an integral over that input alone, so S1 has no sampling error. For ST and the
 * variance, only the part that comes from interactions is left to sample.
 */

/** What an engine computes. `x` holds the inputs on the unit interval, one input after the other. */
export interface KernelFitter {
  /** The squared error on each held-out fold: `gammas` by {@link FOLDS} by `ridges`. */
  crossValidate: (x: Float64Array, y: Float64Array, fold: Int32Array, gammas: Float64Array, ridges: Float64Array) => Float64Array;
  /** The rows of the centres of the bumps, and their heights. */
  fit: (x: Float64Array, y: Float64Array, gamma: number, ridge: number) => { picks: Int32Array; coefficients: Float64Array };
}

export interface KernelIndices {
  S1: Float64Array;
  ST: Float64Array;
}

/** The surrogate of one output, before its indices. */
export interface KernelSurrogate {
  gamma: number;
  ridge: number;
  /** The error on held-out rows, and the standard deviation of the output, in the units of the output. */
  cvRmse: number;
  stdY: number;
  /** The indices from the rows `rows`, which can hold a row more than once. Every `block` has its own points. */
  indices: (rows: Int32Array, block: number) => KernelIndices;
}

export const FOLDS = 10;

/** Most bumps. */
export const CENTRES = 300;

/** The fit stops when the bumps describe every row this well, or the output: `_DEFAULT_TOL_POWER` and `_DEFAULT_TOL_RESIDUAL`. */
export const [TOL_POWER, TOL_RESIDUAL] = [5e-8, 1e-4];

/** Points for the interactions. */
const POINTS = 2048;

const spaced = (from: number, to: number, count: number) => Float64Array.from({ length: count }, (_, i) => 10 ** (from + ((to - from) * i) / (count - 1)));

/** The grids of the search: `_GAMMA_GRID` and `_RIDGE_GRID_F64`. */
const GAMMAS = spaced(-2, Math.log10(50), 10);
const RIDGES = spaced(-6 - 16 / 9, -2, 14);

/** The fold of each row. The golden ratio spreads neighbours over the folds, also in a sorted table. */
function foldsOf(n: number): Int32Array {
  const golden = (Math.sqrt(5) - 1) / 2;
  const place = Float64Array.from({ length: n }, (_, i) => (i * golden) % 1);
  const order = Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => place[a] - place[b]);
  const fold = new Int32Array(n);

  for (let i = 0; i < n; i++) fold[order[i]] = i % FOLDS;

  return fold;
}

/** Gauss-Legendre points and weights on 0 to 1. A narrow bump needs more of them. */
function integral(gamma: number) {
  const count = 8 + Math.ceil(2 * Math.sqrt(gamma));

  return Array.from({ length: count }, (_, i) => {
    let x = Math.cos((Math.PI * (i + 0.75)) / (count + 0.5));
    let slope = 1;

    for (let step = 0; step < 6; step++) {
      let [before, p] = [1, x];

      for (let k = 2; k <= count; k++) [before, p] = [p, ((2 * k - 1) * x * p - (k - 1) * before) / k];
      slope = (count * (x * p - before)) / (x * x - 1);
      x -= p / slope;
    }

    return { at: (1 + x) / 2, weight: 1 / ((1 - x * x) * slope * slope) };
  });
}

/** The first `count` prime numbers. */
function primes(count: number): number[] {
  const found: number[] = [];

  for (let p = 2; found.length < count; p++) if (found.every((q) => p % q !== 0)) found.push(p);

  return found;
}

/** The product of each of the first rows of a matrix with `v`, one for each number of `out`. A row starts every `stride` numbers. */
export function rowProducts(rows: Float64Array, stride: number, v: Float64Array, out: Float64Array): void {
  const [count, length] = [out.length, v.length];
  let r = 0;

  // Four rows at a time read `v` only once for all four, and that is about twice as fast.
  for (; r + 3 < count; r += 4) {
    const a = r * stride;
    const [b, c, d] = [a + stride, a + 2 * stride, a + 3 * stride];
    let [s0, s1, s2, s3] = [0, 0, 0, 0];

    for (let k = 0; k < length; k++) {
      const w = v[k];
      s0 += rows[a + k] * w;
      s1 += rows[b + k] * w;
      s2 += rows[c + k] * w;
      s3 += rows[d + k] * w;
    }

    [out[r], out[r + 1], out[r + 2], out[r + 3]] = [s0, s1, s2, s3];
  }

  for (; r < count; r++) {
    let sum = 0;

    for (let k = 0; k < length; k++) sum += rows[r * stride + k] * v[k];
    out[r] = sum;
  }
}

/**
 * S1 and ST of `sum_c coefficients[c] exp(-gamma |u - centre c|^2)`, for `u` uniform on the unit cube.
 * `centres` holds one input after the other. Every `block` has its own points.
 *
 * With `f_j` the mean over all inputs but `j`, S1 is the variance of `f_j`. The sum of the `f_j`
 * has nothing in common with the rest, so the rest is sampled on its own and added.
 */
export function kernelIndices(centres: Float64Array, coefficients: Float64Array, gamma: number, block: number): KernelIndices {
  const m = coefficients.length;
  const d = centres.length / m;
  const rule = integral(gamma);
  const nodes = rule.length;
  /** For each input, a row per node: the factor of every bump, times its height. */
  const lines = Array.from({ length: d }, () => new Float64Array(nodes * m));
  /** The factors of every bump but that of input `j`, at their means. */
  const others = new Float64Array(d * m).fill(1);
  let mean = 0;

  for (let c = 0; c < m; c++) {
    let all = coefficients[c];

    for (let j = 0; j < d; j++) {
      let middle = 0;

      for (const [q, { at, weight }] of rule.entries()) {
        const factor = Math.exp(-gamma * (at - centres[j * m + c]) ** 2);
        lines[j][q * m + c] = factor * coefficients[c];
        middle += weight * factor;
      }

      for (let k = 0; k < d; k++) if (k !== j) others[k * m + c] *= middle;
      all *= middle;
    }

    mean += all;
  }

  /** `f_j` at the nodes, less the mean. */
  const curves = Array.from({ length: d }, (_, j) => {
    const curve = new Float64Array(nodes);
    rowProducts(lines[j], m, others.subarray(j * m, (j + 1) * m), curve);

    return curve.map((v) => v - mean);
  });

  const own = Float64Array.from(curves, (curve) => curve.reduce((sum, v, q) => sum + rule[q].weight * v * v, 0));
  const inner = new Float64Array(d);
  // The fractional parts of the multiples of the roots of prime numbers fill the cube evenly.
  const steps = primes(d).map(Math.sqrt);
  const factors = new Float64Array(d * m);
  /** The factors of the inputs before `j`, of those after it, and of both. */
  const [before, after, rest] = [new Float64Array(d * m), new Float64Array(m), new Float64Array(m)];
  const line = new Float64Array(nodes);
  let left = 0;

  for (let i = 1 + block * POINTS; i <= (block + 1) * POINTS; i++) {
    let value = -mean;

    for (let j = 0; j < d; j++) {
      const u = (i * steps[j]) % 1;

      for (let c = 0; c < m; c++) {
        const factor = Math.exp(-gamma * (u - centres[j * m + c]) ** 2);
        factors[j * m + c] = factor;
        before[j * m + c] = j === 0 ? 1 : before[(j - 1) * m + c] * factors[(j - 1) * m + c];
        value -= factor * others[j * m + c] * coefficients[c];
      }

      value += mean;
    }

    after.fill(1);

    for (let j = d - 1; j >= 0; j--) {
      for (let c = 0; c < m; c++) {
        rest[c] = before[j * m + c] * after[c];
        after[c] *= factors[j * m + c];
      }

      rowProducts(lines[j], m, rest, line);
      const middle = line.reduce((sum, v, q) => sum + rule[q].weight * v, 0);

      for (let q = 0; q < nodes; q++) inner[j] += (rule[q].weight * (line[q] - middle - curves[j][q]) ** 2) / POINTS;
    }

    for (let c = 0; c < m; c++) value += after[c] * coefficients[c];
    left += (value * value) / POINTS;
  }

  const variance = own.reduce((sum, v) => sum + v, left);
  const share = (v: number) => (variance > 0 ? v / variance : NaN);

  return { S1: own.map(share), ST: own.map((v, j) => share(v + inner[j])) };
}

/** Search the width and the ridge of the kernel for one output. `x` holds one input after the other, on the unit interval. `scale` is a power of 2 that brings the spread of `y` near 1. */
export function kernelSurrogate({ crossValidate, fit }: KernelFitter, x: Float64Array, y: Float64Array, scale: number): KernelSurrogate {
  const n = y.length;
  const d = x.length / n;

  const variance = (values: Float64Array) => values.reduce((sum, v) => sum + v * v, 0) / n;

  /** The values less their mean, or null when they have no variance. A variance below the smallest normal number counts as none, as in jaxgsa. */
  const centred = (values: Float64Array) => {
    const start = values.map((v) => v * scale - values[0] * scale);
    const mean = start.reduce((sum, v) => sum + v, 0) / n;
    const rest = start.map((v) => v - mean);

    return start.every((v) => v === 0) || variance(rest) / scale / scale < 2 ** -1022 ? null : rest;
  };

  const own = centred(y);
  const none = { S1: new Float64Array(d).fill(NaN), ST: new Float64Array(d).fill(NaN) };

  if (!own) return { gamma: NaN, ridge: NaN, cvRmse: NaN, stdY: 0, indices: () => none };
  const errors = crossValidate(x, own, foldsOf(n), GAMMAS, RIDGES);
  let best = { gamma: NaN, ridge: NaN, error: Infinity };

  for (const [g, gamma] of GAMMAS.entries()) {
    for (const [r, ridge] of RIDGES.entries()) {
      let error = 0;

      for (let f = 0; f < FOLDS; f++) error += errors[(g * FOLDS + f) * RIDGES.length + r];

      if (error < best.error) best = { gamma, ridge, error };
    }
  }

  const { gamma, ridge, error } = best;

  if (!(error < Infinity)) throw new Error("vkoga: no kernel width gives a finite error on held-out rows");

  return {
    gamma, ridge,
    cvRmse: Math.sqrt(error / n) / scale,
    stdY: Math.sqrt(variance(own)) / scale,
    indices: (rows, block) => {
      const values = centred(Float64Array.from(rows, (i) => y[i]));

      if (!values) return none;
      const points = new Float64Array(n * d);

      for (let j = 0; j < d; j++) for (let i = 0; i < n; i++) points[j * n + i] = x[j * n + rows[i]];
      const { picks, coefficients } = fit(points, values, gamma, ridge);
      const m = picks.length;
      const centres = new Float64Array(d * m);

      for (let j = 0; j < d; j++) for (let c = 0; c < m; c++) centres[j * m + c] = points[j * n + picks[c]];

      return kernelIndices(centres, coefficients, gamma, block);
    },
  };
}
