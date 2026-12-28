/**
 * The HDMR fit (high-dimensional model representation): the output as a sum of one curve per input and one
 * surface per pair of inputs. Its terms share out the variance.
 *
 * Port of `src/jaxgsa/hdmr/_resample.py`, with its defaults: order 2 and cubic B-splines on two intervals,
 * so 5 functions per input and their 25 products per pair. A resample repeats rows, and that is the same as
 * a weight per row. So one function serves the estimate and the resamples.
 *
 * As in our Rust kernel (`engines/rust/src/hdmr.rs`), a pair needs only 16 products. The 5 splines of an
 * input add up to a constant, and a product with a constant is a curve of one input. The curves already
 * have those. With fewer rows than products, the solve works on the rows, which gives the same terms.
 */

import type { ProblemSpec } from "@/jaxgsa/sampling";
import { extent, powerOfTwoScale } from "@/jaxgsa/moments";
import { unitColumn } from "../../../../engines/rust/web/src/unit";
import { addGram, cholesky, dot, eigen, solve } from "./matrix";

const SPLINES = 5;

/** The ridge of the fit, over the mean square of a column. */
const RIDGE = 1e-6;

/** Most passes over the inputs in the fit of the curves. */
const SWEEPS = 100;

/** Below this share of the largest, an eigenvalue or a pair counts as nothing. */
const ROOT_EPS = Math.sqrt(Number.EPSILON);

/** What the splines of one input add up to inside its range. */
const SPLINE_SUM = 8;

/** Rows whose products are held at a time. */
const BLOCK = 64;

/** How well the sum of all terms matches the output, on the rows of the fit. */
export interface HdmrDiagnostics {
  explainedVariance: number;
  /** The sum of S over all terms. */
  total: number;
  rmse: number;
  stdY: number;
}

export interface HdmrIndices {
  S1: Float64Array;
  ST: Float64Array;
  diagnostics: HdmrDiagnostics;
}

/** The cubic B-spline over the knots 0 to 4. */
function cubic(u: number): number {
  if (!(u >= 0 && u <= 4)) return 0;

  if (u < 1) return u ** 3 / 6;

  if (u < 2) return (-3 * u ** 3 + 12 * u ** 2 - 12 * u + 4) / 6;

  if (u < 3) return (3 * u ** 3 - 24 * u ** 2 + 60 * u - 44) / 6;

  return (4 - u) ** 3 / 6;
}

/** Four rows of 5 with length 1 that add up to 0. They leave the constant out of the splines. */
const TURN = Array.from({ length: SPLINES - 1 }, (_, f) => {
  const length = Math.sqrt((f + 1) * (f + 2));

  return Array.from({ length: SPLINES }, (_v, e) => (e <= f ? 1 / length : e === f + 1 ? -(f + 1) / length : 0));
});

/** One output on the rows that take part, centred and with its spread near 1. Each value times the root of its weight. */
function centred(y: Float64Array, rows: number[], weights: Float64Array, n: number) {
  const own = Float64Array.from(rows, (i) => y[i]);
  const [low, high] = extent(own);
  const scale = powerOfTwoScale(low, high);
  const values = own.map((v) => v * scale - own[0] * scale);
  const mean = values.reduce((sum, v, t) => sum + weights[rows[t]] * v, 0) / n;
  const u = values.map((v, t) => Math.sqrt(weights[rows[t]]) * (v - mean));
  const squares = dot(u, 0, u, 0, u.length);
  const still = low === high || squares / n / scale / scale < 2 ** -1022;

  return { u, scale, squares: still ? NaN : squares };
}

/** Fits the curves of the inputs in turn to what the others leave, until they hardly move. */
function backfit(gram: Float64Array, moments: Float64Array, D: number): Float64Array | null {
  const P = SPLINES * D;
  const c = new Float64Array(P);

  const factors = Array.from({ length: D }, (_, j) => {
    const own = Float64Array.from({ length: SPLINES ** 2 }, (_v, k) => gram[(j * SPLINES + Math.floor(k / SPLINES)) * P + j * SPLINES + (k % SPLINES)]);
    let trace = 0;

    for (let f = 0; f < SPLINES; f++) trace += own[f * (SPLINES + 1)];

    for (let f = 0; f < SPLINES; f++) own[f * (SPLINES + 1)] += (RIDGE * trace) / SPLINES;

    return cholesky(own, SPLINES) ? own : null;
  });

  if (factors.includes(null)) return null;

  /** Fit input `j`. The first pass leaves the other inputs out. Returns the squares of its coefficients. */
  const fitOne = (j: number, alone: boolean, to: Float64Array): number => {
    const from = j * SPLINES;

    const right = Float64Array.from({ length: SPLINES }, (_, f) => {
      const row = (from + f) * P;

      return moments[from + f] - (alone ? 0 : dot(gram, row, c, 0, P) - dot(gram, row + from, c, from, SPLINES));
    });

    solve(factors[j]!, SPLINES, right);
    to.set(right, from);

    return dot(right, 0, right, 0, SPLINES);
  };

  const first = new Float64Array(P);
  const energy = Array.from({ length: D }, (_, j) => fitOne(j, true, first));
  c.set(first);

  for (let sweep = 0; sweep < SWEEPS; sweep++) {
    let [moved, largest] = [0, 0];

    for (let j = 0; j < D; j++) {
      const now = fitOne(j, false, c);
      moved = Math.max(moved, Math.abs(now - energy[j]));
      largest = Math.max(largest, now);
      energy[j] = now;
    }

    if (!(moved > 1e-3 * largest)) break;
  }

  return c;
}

/** Returns the fit for a set of weights, one per row. A weight is how often the row is there. */
export function hdmrFitter({ names, marginals }: ProblemSpec, x: Float64Array, ys: Float64Array[]): (weights: Float64Array) => HdmrIndices[] {
  const D = names.length;
  const n = x.length / D;
  const P = SPLINES * D;
  const pairs = names.flatMap((_, j) => names.slice(j + 1).map((_n, k): [number, number] => [j, j + 1 + k]));
  const splines = new Float64Array(n * P);
  const turned = new Float64Array(n * (SPLINES - 1) * D);
  /** Every row lies in its ranges, so that the splines of each input add up to the constant. */
  let inside = true;

  for (const [j, spec] of marginals.entries()) {
    const unit = unitColumn(spec, x, D, j);

    for (let i = 0; i < n; i++) {
      const own = splines.subarray(i * P + j * SPLINES, i * P + (j + 1) * SPLINES);

      for (let f = 0; f < SPLINES; f++) own[f] = Math.max(0, cubic(2 * unit[i] - f + 3)) * SPLINE_SUM;

      for (const [f, row] of TURN.entries()) turned[(i * D + j) * (SPLINES - 1) + f] = row.reduce((sum, v, e) => sum + v * own[e], 0);
      inside &&= Math.abs(own.reduce((sum, v) => sum + v, 0) - SPLINE_SUM) <= 1e-9 * SPLINE_SUM;
    }
  }

  return (weights) => {
    const rows = Array.from(weights.keys()).filter((i) => weights[i] > 0);
    const N = rows.length;
    const root = Float64Array.from(rows, (i) => Math.sqrt(weights[i]));
    const outputs = ys.map((y) => centred(y, rows, weights, n));
    const b1 = new Float64Array(N * P);

    for (const [t, i] of rows.entries()) for (let p = 0; p < P; p++) b1[t * P + p] = root[t] * splines[i * P + p];

    const g1 = new Float64Array(P * P);
    addGram(b1, N, P, g1);

    for (let i = 0; i < P; i++) for (let j = 0; j < i; j++) g1[j * P + i] = g1[i * P + j];

    const z1 = outputs.map(({ u }) => {
      const z = new Float64Array(P);

      for (let t = 0; t < N; t++) for (let p = 0; p < P; p++) z[p] += u[t] * b1[t * P + p];

      return z;
    });

    const c1 = z1.map((z) => backfit(g1, z, D));
    const missing = () => ({ S1: new Float64Array(D).fill(NaN), ST: new Float64Array(D).fill(NaN), diagnostics: { explainedVariance: NaN, total: NaN, rmse: NaN, stdY: NaN } });

    // Every output has the same matrices, so they fail for all of them.
    if (c1.some((c) => c === null)) return ys.map(missing);
    const surfaces = pairs.length === 0 ? null : fitPairs();

    if (pairs.length > 0 && !surfaces) return ys.map(missing);

    /** Solve all pairs together. They fit what the curves leave, with everything that a curve could fit taken out. */
    function fitPairs() {
      const { values, vectors } = eigen(g1, P);
      const largest = Math.max(...values);
      // The curves of different inputs share the constant, so some directions are empty.
      const kept = Array.from(values.keys()).filter((i) => values[i] > ROOT_EPS * largest);
      // A direction that is left out but not empty stays with the pairs. They then need all 25 products.
      const r = inside && values.every((v) => v > ROOT_EPS * largest || v <= P * Number.EPSILON * largest) ? SPLINES - 1 : SPLINES;
      const [from, size] = [r === SPLINES ? splines : turned, r * r];
      const k = pairs.length * size;
      const inverse = new Float64Array(kept.length * P);

      for (const [a, i] of kept.entries()) for (let p = 0; p < P; p++) inverse[a * P + p] = vectors[i * P + p] / Math.sqrt(values[i]);

      /** The products of row `t`, times the root of its weight. */
      const products = (t: number, to: Float64Array, at: number) => {
        const base = rows[t] * r * D;

        for (const [j, l] of pairs) {
          for (let f = 0; f < r; f++) {
            const left = root[t] * from[base + j * r + f];

            for (let e = 0; e < r; e++) to[at++] = left * from[base + l * r + e];
          }
        }
      };

      const dual = N < k;
      const held = new Float64Array((dual ? N : BLOCK) * k);
      const g21 = new Float64Array(k * P);
      const system = dual ? new Float64Array(N * N) : new Float64Array(k * k);
      const z2 = outputs.map(() => new Float64Array(k));
      const raw = new Float64Array(pairs.length);

      for (let start = 0; start < N; start += BLOCK) {
        const [count, at] = [Math.min(BLOCK, N - start), dual ? start * k : 0];

        for (let t = start; t < start + count; t++) {
          const row = at + (t - start) * k;
          products(t, held, row);

          for (let a = 0; a < k; a++) {
            const v = held[row + a];

            for (let p = 0; p < P; p++) g21[a * P + p] += v * b1[t * P + p];
          }

          for (const [o, { u }] of outputs.entries()) for (let a = 0; a < k; a++) z2[o][a] += u[t] * held[row + a];

          for (let q = 0; q < pairs.length; q++) raw[q] += dot(held, row + q * size, held, row + q * size, size);
        }

        if (!dual) addGram(held, count, k, system);
      }

      for (const [q, [j, l]] of pairs.entries()) {
        if (r < SPLINES) {
          // The products with the constant, that the 16 leave out.
          const square = SPLINE_SUM ** 2 / SPLINES;
          let both = 0;

          for (const input of [j, l]) for (let f = 0; f < SPLINES; f++) both += g1[(input * SPLINES + f) * (P + 1)];
          raw[q] += square * (both - n * square);
        }

        raw[q] /= SPLINES ** 2;
      }

      // The curves that fit each product best: `along` row by row.
      const half = new Float64Array(k * kept.length);
      const along = new Float64Array(k * P);

      for (let a = 0; a < k; a++) {
        for (let i = 0; i < kept.length; i++) {
          const v = dot(g21, a * P, inverse, i * P, P);
          half[a * kept.length + i] = v;

          for (let p = 0; p < P; p++) along[a * P + p] += v * inverse[i * P + p];
        }
      }

      if (dual) {
        for (let t = 0; t < N; t++) for (let a = 0; a < k; a++) held[t * k + a] -= dot(along, a * P, b1, t * P, P);
      } else {
        for (let a = 0; a < k; a++) for (let b = 0; b <= a; b++) system[a * k + b] -= dot(half, a * kept.length, half, b * kept.length, kept.length);
      }

      /** What a pair keeps after the curves are taken out. */
      const own = Float64Array.from(pairs, (_, q) => {
        let sum = 0;

        for (let a = q * size; a < (q + 1) * size; a++) {
          if (!dual) sum += system[a * (k + 1)];
          else for (let t = 0; t < N; t++) sum += held[t * k + a] ** 2;
        }

        return sum / SPLINES ** 2;
      });

      const most = Math.max(...own);
      const ridge = own.map((v, q) => Math.max(RIDGE * v, ROOT_EPS * raw[q]));
      const live = (a: number) => own[Math.floor(a / size)] > ROOT_EPS * most;

      if (dual) {
        const scaled = new Float64Array(N * k);

        for (let a = 0; a < k; a++) {
          const by = live(a) ? 1 / Math.sqrt(ridge[Math.floor(a / size)]) : 0;

          for (let t = 0; t < N; t++) scaled[t * k + a] = by * held[t * k + a];
        }

        for (let t = 0; t < N; t++) for (let s = 0; s <= t; s++) system[t * N + s] = dot(scaled, t * k, scaled, s * k, k) + (s === t ? 1 : 0);

        if (!cholesky(system, N)) return null;

        const found = outputs.map(({ u }, o) => {
          const rest = u.map((v, t) => v - dot(b1, t * P, c1[o]!, 0, P));
          solve(system, N, rest);
          const c = new Float64Array(k);

          for (let t = 0; t < N; t++) for (let a = 0; a < k; a++) c[a] += rest[t] * scaled[t * k + a];

          return c.map((v, a) => (live(a) ? v / Math.sqrt(ridge[Math.floor(a / size)]) : 0));
        });

        return { size, k, products, along, found };
      }

      for (let a = 0; a < k; a++) {
        if (live(a)) {
          system[a * (k + 1)] += ridge[Math.floor(a / size)];
          continue;
        }

        // A pair that holds nothing beyond the curves gets no part.
        system.fill(0, a * k, a * k + a);

        for (let b = a + 1; b < k; b++) system[b * k + a] = 0;
        system[a * (k + 1)] = 1;
      }

      if (!cholesky(system, k)) return null;

      const found = outputs.map((_, o) => {
        const rest = z1[o].map((v, p) => v - dot(g1, p * P, c1[o]!, 0, P));
        const c = z2[o].map((v, a) => (live(a) ? v - dot(g21, a * P, c1[o]!, 0, P) - dot(along, a * P, rest, 0, P) : 0));
        solve(system, k, c);

        return c;
      });

      return { size, k, products, along, found };
    }

    return outputs.map(({ u, scale, squares }, o) => {
      const terms = D + pairs.length;
      // The value of every term in every row, times the root of its weight.
      const parts = new Float64Array(N * terms);

      for (let t = 0; t < N; t++) for (let j = 0; j < D; j++) parts[t * terms + j] = dot(b1, t * P + j * SPLINES, c1[o]!, j * SPLINES, SPLINES);

      if (surfaces) {
        const { size, k, products, along, found } = surfaces;
        const line = new Float64Array(k);
        const curves = new Float64Array(pairs.length * P);

        for (let a = 0; a < k; a++) for (let p = 0; p < P; p++) curves[Math.floor(a / size) * P + p] += along[a * P + p] * found[o][a];

        for (let t = 0; t < N; t++) {
          products(t, line, 0);

          for (let q = 0; q < pairs.length; q++) parts[t * terms + D + q] = dot(line, q * size, found[o], q * size, size) - dot(b1, t * P, curves, q * P, P);
        }
      }

      const [sums, own, all] = [new Float64Array(terms), new Float64Array(terms), new Float64Array(terms)];
      let [sum, left] = [0, 0];

      for (let t = 0; t < N; t++) {
        let whole = 0;

        for (let q = 0; q < terms; q++) whole += parts[t * terms + q];
        sum += root[t] * whole;
        left += (u[t] - whole) ** 2;

        for (let q = 0; q < terms; q++) {
          const v = parts[t * terms + q];
          sums[q] += root[t] * v;
          own[q] += v * v;
          all[q] += v * whole;
        }
      }

      // The part of a term alone (Sa in Python), and with what it shares with the other terms (S).
      const Sa = own.map((v, q) => Math.max(0, v - sums[q] ** 2 / n) / squares);
      const S = all.map((v, q) => (v - (sums[q] * sum) / n) / squares);
      const ST = S.slice(0, D);

      for (const [q, pair] of pairs.entries()) for (const j of pair) ST[j] += S[D + q];
      const total = S.reduce((a, v) => a + v, 0);

      return {
        S1: Sa.slice(0, D), ST,
        diagnostics: { explainedVariance: 1 - left / squares, total, rmse: Math.sqrt(left / n) / scale, stdY: Math.sqrt(squares / n) / scale },
      };
    });
  };
}
