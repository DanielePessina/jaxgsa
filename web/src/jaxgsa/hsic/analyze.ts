/**
 * HSIC port (Hilbert-Schmidt independence criterion): how strongly an output depends on each input.
 *
 * Port of `src/jaxgsa/hsic/_analyze.py`. Two rows are alike in a variable when their values lie close
 * together: a Gaussian kernel K, whose width is the median distance between two values. HSIC is large when
 * rows that are alike in an input are also alike in the output. It is the mean of the products of the two
 * centred kernels over all pairs of rows.
 *
 * A Gaussian kernel is close to a product U U' with few columns. Then HSIC is the sum of squares of the small
 * matrix U'V, so a permutation of the rows costs little. The total index multiplies the kernels of all
 * inputs, which needs all pairs of rows. Both ways are those of our Rust kernel (`engines/rust/src/hsic.rs`).
 */

import { generator } from "@/jaxgsa/bootstrap";
import { extent, powerOfTwoScale, varianceState } from "@/jaxgsa/moments";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { unitColumn } from "../../../../engines/rust/web/src/unit";

export const PERMUTATIONS = 200;

/** Largest rest of a row that a factor leaves out, over the largest one at the start. */
const RANK_TOLERANCE = 1e-14;

/** The smallest usable HSIC of a variable with itself. Below it, the kernel is mostly rounding error. */
const LEAST_HSIC = (32 * Number.EPSILON) ** 2;

export interface HsicIndices {
  /** HSIC of the input and the output, over what each has with itself: 0 to 1. */
  R2: Float64Array;
  /** The part of the dependence on all inputs that is lost without this one. */
  T: Float64Array;
  /** The share of random orders of the output that reach the same HSIC. */
  p_values: Float64Array;
}

/** Pairs of the sorted values that are at most `distance` apart. */
function pairsWithin(sorted: Float64Array, distance: number): number {
  let found = 0;

  for (let i = 0, end = 0; i < sorted.length; i++) {
    while (end < sorted.length && sorted[end] - sorted[i] <= distance) end++;
    found += end - i - 1;
  }

  return found;
}

/** The median of the squared distances between two values that differ. 1 when all values are equal. */
export function medianSquaredDistance(values: Float64Array): number {
  const sorted = values.slice().sort();
  const equal = pairsWithin(sorted, 0);
  const apart = (sorted.length * (sorted.length - 1)) / 2 - equal;

  if (apart === 0) return 1;

  /** The distance with this place among all pairs, by halving. */
  const at = (place: number) => {
    let [below, above] = [0, sorted[sorted.length - 1] - sorted[0]];

    for (;;) {
      const middle = below / 2 + above / 2;

      if (middle <= below || middle >= above) return above;

      if (pairsWithin(sorted, middle) > place) above = middle;
      else below = middle;
    }
  };

  const [low, high] = [at(equal + Math.ceil(apart / 2) - 1), at(equal + Math.floor(apart / 2))];

  return (low ** 2 + high ** 2) / 2;
}

/** The check for values that are almost equal reads at most this many rows. */
const TIE_ROWS = 2048;

/** Most values lie close together, but are not equal: the median distance is far below the spread. */
export function hasNearTies(values: Float64Array): boolean {
  const step = Math.ceil(values.length / TIE_ROWS);
  const some = values.filter((_, i) => i % step === 0);
  const unit = powerOfTwoScale(...extent(some));
  const scaled = some.map((v) => v * unit);
  const mean = scaled.reduce((sum, v) => sum + v, 0) / scaled.length;
  const variance = scaled.reduce((sum, v) => sum + (v - mean) ** 2, 0) / scaled.length;

  return variance > 0 && medianSquaredDistance(scaled) < 1e-6 * variance;
}

/** The Gaussian kernel K of one variable. */
interface Kernel {
  values: Float64Array;
  /** K = exp(-(scale * distance)^2) */
  scale: number;
  /** Columns of the factor. 0 when all values are equal. */
  rank: number;
  /** The centred factor, row by row. */
  factor: Float64Array;
  /** The mean of each row of K, and of all of K. */
  means: Float64Array;
  grand: number;
}

/**
 * Pivoted Cholesky of G, where G[i, j] = E[i, j] - E[i, 0] - E[j, 0] and E = K - 1. G has the same centred form
 * as K. For a wide kernel K is 1 plus something small, and G is only the small part, so it keeps its digits.
 */
function kernelOf(values: Float64Array): Kernel {
  const n = values.length;
  const scale = 1 / Math.sqrt(2 * medianSquaredDistance(values));
  const lessOne = (i: number, j: number) => Math.expm1(-((scale * (values[i] - values[j])) ** 2));
  const first = Float64Array.from({ length: n }, (_, i) => lessOne(i, 0));
  const left = first.map((v) => -2 * v);
  const least = RANK_TOLERANCE * Math.max(...extent(left));
  const columns: Float64Array[] = [];

  while (columns.length < n) {
    const pivot = left.reduce((best, v, i) => (v > left[best] ? i : best), 0);

    if (left[pivot] <= least) break;
    const own = new Float64Array(n);

    for (let i = 0; i < n; i++) own[i] = lessOne(i, pivot) - first[i] - first[pivot];

    for (const before of columns) for (let i = 0, by = before[pivot]; i < n; i++) own[i] -= by * before[i];
    const root = Math.sqrt(left[pivot]);

    for (let i = 0; i < n; i++) {
      own[i] /= root;
      left[i] -= own[i] ** 2;
    }

    left[pivot] = 0;
    columns.push(own);
  }

  const mean = (list: Float64Array) => list.reduce((sum, v) => sum + v, 0) / n;
  // K[i, j] = 1 + G[i, j] + E[i, 0] + E[j, 0]
  const base = 1 + mean(first);
  const means = first.map((v) => v + base);
  const rank = columns.length;
  const factor = new Float64Array(n * rank);

  columns.forEach((column, k) => {
    const middle = mean(column);

    for (let i = 0; i < n; i++) means[i] += middle * column[i];

    for (let i = 0; i < n; i++) column[i] -= middle;
    // The second pass removes the rounding error of the first mean.
    const rest = mean(column);

    for (let i = 0; i < n; i++) factor[i * rank + k] = column[i] - rest;
  });

  return { values, scale, rank, factor, means, grand: mean(means) };
}

/** The sums of squares of U'V for each input, with the rows of the output in this order. That is n^2 times HSIC. */
function scoresOf(inputs: Kernel[], output: Kernel): (order: Int32Array) => Float64Array {
  const n = output.values.length;
  const { rank, factor } = output;
  const products = inputs.map((k) => new Float64Array(k.rank * rank));

  return (order) => Float64Array.from(inputs, (input, d) => {
    const product = products[d].fill(0);

    for (let i = 0; i < n; i++) {
      const from = order[i] * rank;

      for (let a = 0; a < input.rank; a++) {
        const u = input.factor[i * input.rank + a];

        for (let b = 0; b < rank; b++) product[a * rank + b] += u * factor[from + b];
      }
    }

    return product.reduce((sum, v) => sum + v * v, 0);
  });
}

/** `n^2` times the HSIC of the output with all inputs together, and with all but one, over all pairs of rows. */
function totals(inputs: Kernel[], output: Kernel) {
  const n = output.values.length;
  const D = inputs.length;
  const without = new Float64Array(D);
  const lifted = new Float64Array(D);
  const after = new Float64Array(D + 1).fill(1);
  const centred = ({ values, scale, means, grand }: Kernel, i: number, j: number) => Math.exp(-((scale * (values[i] - values[j])) ** 2)) - means[i] - means[j] + grand;
  let full = 0;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      for (let d = 0; d < D; d++) lifted[d] = 1 + centred(inputs[d], i, j);

      for (let d = D - 1; d > 0; d--) after[d] = after[d + 1] * lifted[d];
      // The kernels are symmetric, so a pair counts twice.
      let before = (i === j ? 1 : 2) * centred(output, i, j);

      for (let d = 0; d < D; d++) {
        without[d] += before * after[d + 1];
        before *= lifted[d];
      }

      full += before;
    }
  }

  return { full, without };
}

/** The dependence of a scalar output on each input. `x` is (N, D) row by row. Mirrors `jaxgsa.hsic.analyze` with its defaults. */
export function analyzeHsic(problem: ProblemSpec, x: Float64Array, y: Float64Array, seed = 0): HsicIndices {
  const D = problem.names.length;
  const n = y.length;

  if (x.length !== n * D) throw new Error(`hsic: x has ${x.length / D} rows but y has ${n} values`);

  if (n < 4) throw new Error(`hsic: at least 4 rows are required, got ${n}`);
  const none = () => new Float64Array(D).fill(NaN);

  if (varianceState(y)) return { R2: none(), T: none(), p_values: none() };
  const unit = powerOfTwoScale(...extent(y));
  const output = kernelOf(y.map((v) => v * unit));
  const inputs = problem.marginals.map((spec, d) => kernelOf(unitColumn(spec, x, D, d)));
  const scores = scoresOf(inputs, output);
  const order = Int32Array.from({ length: n }, (_, i) => i);
  const seen = scores(order);
  const squares = n * n;
  const self = [...inputs, output].map((k) => scoresOf([k], k)(order)[0] / squares);
  const ownOutput = self[D];
  const reached = new Float64Array(D);
  // Rounding must not decide between equal values.
  const slack = ((n < 64 ? 16384 : 1024) * Number.EPSILON) / n;
  const next = generator(seed);

  for (let p = 0; p < PERMUTATIONS; p++) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor((next() / 4294967296) * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }

    scores(order).forEach((score, d) => {
      if (score / squares >= seen[d] / squares - slack * Math.sqrt(self[d]) * Math.sqrt(ownOutput)) reached[d]++;
    });
  }

  const { full, without } = totals(inputs, output);
  const still = inputs.map(({ values }) => values.every((v) => v === values[0]));
  const lost = self.map((own) => own < LEAST_HSIC || ownOutput < LEAST_HSIC);

  return {
    R2: seen.map((score, d) => (still[d] ? 0 : lost[d] ? NaN : score / squares / (Math.sqrt(self[d]) * Math.sqrt(ownOutput)))),
    T: without.map((rest) => (Math.abs(full / squares) < Number.EPSILON ? NaN : 1 - rest / full)),
    p_values: reached.map((count, d) => (lost[d] && !still[d] ? NaN : (count + 1) / (PERMUTATIONS + 1))),
  };
}
