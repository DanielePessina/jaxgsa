/**
 * VKOGA (vectorial kernel orthogonal greedy algorithm) on one output, for independent inputs: a
 * smooth function made of Gaussian bumps, and its S1 and ST. An engine gives the cross-validation
 * and the fit. The rest is here, for the Rust engine and for the JAX engine of the studio.
 *
 * jaxgsa takes S1 and ST from random points. With independent inputs, the integral of a bump is a
 * product of integrals over one input. So here S1 and ST have no sampling error.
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
  /** The indices from the rows `rows`, which can hold a row more than once. */
  indices: (rows: Int32Array) => KernelIndices;
}

export const FOLDS = 10;

/** Most bumps. */
export const CENTRES = 300;

/** The fit stops when the bumps describe every row this well, or the output: `_DEFAULT_TOL_POWER` and `_DEFAULT_TOL_RESIDUAL`. */
export const [TOL_POWER, TOL_RESIDUAL] = [5e-8, 1e-4];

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

/** Points that integrate the product of two bumps to about 13 digits. */
const nodesFor = (gamma: number) => 6 + Math.ceil(3.4 * Math.sqrt(gamma));

/** Gauss-Legendre points and weights on 0 to 1. */
function integral(count: number) {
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

/** The variance over the unit cube, and its parts: from the curve of each input alone, and from all that an input takes part in. */
interface Parts {
  variance: number;
  own: Float64Array;
  all: Float64Array;
}

/**
 * The parts from the integrals of all pairs of bumps. A sum over pairs loses digits when the bumps
 * are much higher than the surface and nearly cancel. Then the answer is null.
 */
function partsOfPairs(centres: Float64Array, coefficients: Float64Array, gamma: number): Parts | null {
  const m = coefficients.length;
  const d = centres.length / m;
  const rule = integral(nodesFor(gamma));
  const nodes = rule.length;
  /** For each input, a row per bump: its factor at the nodes, times the root of the weight. */
  const lines = Array.from({ length: d }, (_, j) => Float64Array.from({ length: m * nodes }, (_, i) => {
    const { at, weight } = rule[i % nodes];

    return Math.sqrt(weight) * Math.exp(-gamma * (at - centres[j * m + Math.floor(i / nodes)]) ** 2);
  }));
  /** For each input, the mean of the factor of every bump. */
  const means = lines.map((line) => Float64Array.from({ length: m }, (_, c) => rule.reduce((sum, { weight }, q) => sum + Math.sqrt(weight) * line[c * nodes + q], 0)));
  const products = Array.from({ length: d }, () => new Float64Array(m));
  const [own, all] = [new Float64Array(d), new Float64Array(d)];
  let [square, squareOfMean, size] = [0, 0, 0];

  for (let c = 0; c < m; c++) {
    for (let j = 0; j < d; j++) rowProducts(lines[j], nodes, lines[j].subarray(c * nodes, (c + 1) * nodes), products[j]);

    for (let e = 0; e < m; e++) {
      let both = coefficients[c] * coefficients[e];
      let apart = both;

      for (let j = 0; j < d; j++) {
        both *= products[j][e];
        apart *= means[j][c] * means[j][e];
      }

      square += both;
      size += Math.abs(both);
      squareOfMean += apart;

      for (let j = 0; j < d; j++) {
        const ratio = (means[j][c] * means[j][e]) / products[j][e];
        all[j] += both * (1 - ratio);
        own[j] += apart * (1 / ratio - 1);
      }
    }
  }

  const variance = square - squareOfMean;

  return variance > 1e-11 * size ? { variance, own, all } : null;
}

/** Most products of polynomials. */
const TERMS = 20_000;

/**
 * The parts from the surface written in Legendre polynomials. The variance is then a sum of squares,
 * so no digits are lost. Wide bumps need only polynomials of a low degree.
 */
function partsOfPolynomials(centres: Float64Array, coefficients: Float64Array, gamma: number): Parts {
  const m = coefficients.length;
  const d = centres.length / m;
  let degree = 0;

  for (let terms = 1; degree < 40; degree++) {
    terms *= (d + degree + 1) / (degree + 1);

    if (terms > TERMS) break;
  }

  const rule = integral(nodesFor(gamma) + degree);

  /** For each input and degree, the integral of the polynomial times the factor of every bump. */
  const factors = Array.from({ length: d }, (_, j) => {
    const found = Array.from({ length: degree + 1 }, () => new Float64Array(m));

    for (const { at, weight } of rule) {
      const values = [1, 2 * at - 1];

      for (let k = 2; k <= degree; k++) values.push(((2 * k - 1) * values[1] * values[k - 1] - (k - 1) * values[k - 2]) / k);

      for (let c = 0; c < m; c++) {
        const factor = weight * Math.exp(-gamma * (at - centres[j * m + c]) ** 2);

        for (let k = 0; k <= degree; k++) found[k][c] += factor * values[k] * Math.sqrt(2 * k + 1);
      }
    }

    return found;
  });

  const [own, all] = [new Float64Array(d), new Float64Array(d)];
  const products = [coefficients, ...Array.from({ length: d - 1 }, () => new Float64Array(m))];
  const used: number[] = [];
  let variance = 0;

  /** Go through the degrees of input `j` and of the inputs after it, with at most `rest` in all. */
  const visit = (j: number, rest: number) => {
    const before = products[j];

    for (let k = 0; k <= rest; k++) {
      const factor = factors[j][k];

      if (k === 1) used.push(j);

      if (j < d - 1) {
        const next = products[j + 1];

        for (let c = 0; c < m; c++) next[c] = before[c] * factor[c];
        visit(j + 1, rest - k);
      } else if (used.length > 0) {
        let sum = 0;

        for (let c = 0; c < m; c++) sum += before[c] * factor[c];
        variance += sum * sum;

        for (const input of used) all[input] += sum * sum;

        if (used.length === 1) own[used[0]] += sum * sum;
      }
    }

    if (rest > 0) used.pop();
  };

  visit(0, degree);

  return { variance, own, all };
}

/** S1 and ST of `sum_c coefficients[c] exp(-gamma |u - centre c|^2)`, for `u` uniform on the unit cube. `centres` holds one input after the other. */
export function kernelIndices(centres: Float64Array, coefficients: Float64Array, gamma: number): KernelIndices {
  const { variance, own, all } = partsOfPairs(centres, coefficients, gamma) ?? partsOfPolynomials(centres, coefficients, gamma);
  // Rounding can put the share of an input without effect a little below 0.
  const share = (v: number) => (variance > 0 ? Math.min(1, Math.max(0, v / variance)) : NaN);

  return { S1: own.map(share), ST: all.map(share) };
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
    indices: (rows) => {
      const values = centred(Float64Array.from(rows, (i) => y[i]));

      if (!values) return none;
      const points = new Float64Array(n * d);

      for (let j = 0; j < d; j++) for (let i = 0; i < n; i++) points[j * n + i] = x[j * n + rows[i]];
      const { picks, coefficients } = fit(points, values, gamma, ridge);
      const m = picks.length;
      const centres = new Float64Array(d * m);

      for (let j = 0; j < d; j++) for (let c = 0; c < m; c++) centres[j * m + c] = points[j * n + picks[c]];

      return kernelIndices(centres, coefficients, gamma);
    },
  };
}
