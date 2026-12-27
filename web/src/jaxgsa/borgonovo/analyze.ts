/**
 * Borgonovo delta port (scalar output): the given-data moment-independent
 * importance measure plus the given-data first-order Sobol S1.
 *
 * Port of `src/jaxgsa/borgonovo/_analyze.py` restricted to the scalar-output
 * path with `n_bootstrap = 0` (the default): one replicate (the original
 * sample), the Plischke class-count heuristic, a Gaussian KDE on a fixed
 * output grid, and the trapezoid L1 integral that defines delta. The Python
 * kernel casts everything to float64 when x64 is enabled (as the golden
 * generator does), so this port stays in host float64 throughout.
 *
 * Control flow (per-replicate scan, per-class KDE over grid tiles) is host
 * JS loops, the established replacement for `jax.lax.scan`/`map`; the math
 * per tile is elementwise on Float64Arrays.
 */

import { extent, powerOfTwoScale } from "@/jaxgsa/moments";
import type { ProblemSpec } from "@/jaxgsa/sampling";

const SQRT_2PI = Math.sqrt(2 * Math.PI);

export const DEGENERATE_BW_TOL = 1e-2;

export const DEGENERATE_BW_FRACTION = 0.1;

const MAX_CLASSES = 48;

export const DEFAULT_GRID_SIZE = 100;

export interface BorgonovoOptions {
  /** Number of output-grid points for the KDE (default 100). */
  gridSize?: number;
  /** Bandwidth factor; `null` (default) applies the per-class Silverman rule. */
  bandwidth?: number | null;
  /** Class count floor control; `null` (default) uses the Plischke heuristic. */
  nClasses?: number | null;
}

export interface BorgonovoIndices {
  /** Borgonovo delta per parameter, (D,). */
  delta: Float64Array;
  /** Given-data first-order Sobol S1 per parameter, (D,). */
  S1: Float64Array;
}

/**
 * The number of different values of a discrete output, or 0 for a continuous one.
 * A discrete output has 2 to 20 values, each repeated five times or more on
 * average, as in Python.
 */
export function discreteValues(values: Float64Array): number {
  const seen = new Set<number>();

  for (const v of values) if (seen.add(v).size > 20) return 0;

  return seen.size > 1 && seen.size * 5 <= values.length ? seen.size : 0;
}

/** Silverman rule `(0.75 * counts)**(-0.2) * std` (`_kde_bandwidths`). */
export function kdeBandwidth(counts: number, std: number, factor: number | null): number {
  const f = factor ?? Math.pow(0.75 * counts, -0.2);

  return f * std;
}

/** Gaussian density of `values` on the grid, with bandwidth `h` (`_kde_full`, and `_kde` for one class). */
function kde(grid: Float64Array, values: Float64Array, h: number): Float64Array {
  const out = new Float64Array(grid.length);

  if (!(h > 0)) return out;
  const invNorm = 1 / (Math.max(values.length, 1) * h * SQRT_2PI);

  for (let g = 0; g < grid.length; g++) {
    let s = 0;

    for (let i = 0; i < values.length; i++) {
      const u = (grid[g] - values[i]) / h;
      s += Math.exp(-0.5 * u * u);
    }

    out[g] = s * invNorm;
  }

  return out;
}

/** Composite trapezoid rule over the grid (`jnp.trapezoid` with `x=grid`). */
function trapezoid(f: Float64Array, grid: Float64Array): number {
  let acc = 0;

  for (let g = 1; g < grid.length; g++) {
    acc += (grid[g] - grid[g - 1]) * (f[g - 1] + f[g]);
  }

  return acc / 2;
}

/** Plischke heuristic class count (`_plischke_n_classes`). */
export function plischkeNClasses(N: number): number {
  const exponent = 2 / (7 + Math.tanh((1500 - N) / 500));

  return Math.min(Math.ceil(Math.pow(N, exponent)), MAX_CLASSES);
}

/** The first row of each class in the order of an input, and the end of the last class. */
export function classStarts(N: number, M: number): number[] {
  return Array.from({ length: M + 1 }, (_, m) => Math.floor((m / M) * N));
}

/**
 * Scale and centre the output as the Python kernel does. Delta and S1 do not
 * depend on the scale or shift of the output. A power of 2 keeps the product
 * exact, and brings a spread of any size into [0.5, 1), so its squares and
 * densities stay clear of the limits of float64.
 */
export function scaleAndCentre(y: Float64Array): Float64Array {
  const scale = powerOfTwoScale(...extent(y));
  let mean = 0;

  for (let i = 0; i < y.length; i++) mean += (y[i] * scale) / y.length;

  const out = new Float64Array(y.length);

  for (let i = 0; i < y.length; i++) out[i] = y[i] * scale - mean;

  return out;
}

/** The mean, and the sum of the squared distances to it. */
function spreadOf(values: Float64Array) {
  let mean = 0;

  for (const v of values) mean += v;
  mean /= Math.max(values.length, 1);
  let squares = 0;

  for (const v of values) {
    const d = v - mean;
    squares += d * d;
  }

  return { mean, squares };
}

/**
 * True when the raw output is constant or its variance is below the smallest
 * normal float64, 2**-1022, as Python sees on a CPU. Every index is then 0.
 */
export function negligibleVariance(y: Float64Array): boolean {
  const [low, high] = extent(y);

  return low === high || spreadOf(y).squares / y.length < 2 ** -1022;
}

/**
 * Borgonovo delta + given-data S1 for a scalar output. `x` is (N, D)
 * row-major; `y` is (N,). Mirrors `jaxgsa.borgonovo.analyze` with the
 * defaults (`n_bootstrap=0`, `grid_size=100`, Silverman bandwidth,
 * `degenerate_tol=1e-2`, `degenerate_bandwidth="auto"`).
 */
export function analyzeBorgonovo(
  problem: ProblemSpec,
  x: Float64Array | number[],
  y: Float64Array | number[],
  options: BorgonovoOptions = {},
): BorgonovoIndices {
  const xf = x instanceof Float64Array ? x : Float64Array.from(x);
  const yf = y instanceof Float64Array ? y : Float64Array.from(y);
  const D = problem.names.length;
  const N = xf.length / D;

  if (!Number.isInteger(N) || N === 0) {
    throw new Error(
      `borgonovo: x length ${xf.length} is not a multiple of D=${D}`,
    );
  }

  if (yf.length !== N) {
    throw new Error(`borgonovo: x has ${N} rows but y has ${yf.length} values`);
  }

  if (problem.marginals.some((m) => m.kind === "categorical")) throw new Error("borgonovo: categorical inputs are not supported");
  const different = discreteValues(yf);

  if (different > 0) {
    throw new Error(`borgonovo: the output takes only ${different} distinct values, and delta needs a continuous output`);
  }

  const gridSize = options.gridSize ?? DEFAULT_GRID_SIZE;
  const bwFactor = options.bandwidth ?? null;
  const M = options.nClasses ?? plischkeNClasses(N);

  if (negligibleVariance(yf)) return { delta: new Float64Array(D), S1: new Float64Array(D) };
  const ys = scaleAndCentre(yf);

  // Output grid over [y_min, y_max].
  const [yMin, yMax] = extent(ys);
  const grid = new Float64Array(gridSize);
  const span = yMax - yMin;

  for (let g = 0; g < gridSize; g++) grid[g] = yMin + (g / (gridSize - 1)) * span;

  // Full-sample stats.
  const full = spreadOf(ys);
  const yVar = full.squares / N;
  const hFull = kdeBandwidth(N, Math.sqrt(full.squares / (N - 1)), bwFactor);
  const fy = kde(grid, ys, hFull);

  const gridStep = gridSize > 1 ? grid[1] - grid[0] : 0;
  const degenerateFloor = Math.max(DEGENERATE_BW_FRACTION * hFull, gridStep);
  const starts = classStarts(N, M);
  const delta = new Float64Array(D);
  const S1 = new Float64Array(D);

  for (let d = 0; d < D; d++) {
    const column = Float64Array.from({ length: N }, (_, i) => xf[i * D + d]);
    const [low, high] = extent(column);

    // A constant input keeps its 0 (mirrors the Python warn+zero).
    if (low === high) continue;
    const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => column[a] - column[b]);
    let deltaSum = 0;
    let viSum = 0;

    for (let m = 0; m < M; m++) {
      const members = Float64Array.from(order.slice(starts[m], starts[m + 1]), (i) => ys[i]);
      const count = members.length;
      const cls = spreadOf(members);
      const h = kdeBandwidth(Math.max(count, 1), Math.sqrt(cls.squares / Math.max(count - 1, 1)), bwFactor);
      const floored = count > 0 && h < DEGENERATE_BW_TOL * hFull;
      const fyc = kde(grid, members, floored ? degenerateFloor : h);

      // L1 integral of |fy - fyc| over the grid.
      const l1 = trapezoid(fy.map((f, g) => Math.abs(f - fyc[g])), grid);
      deltaSum += (count / (2 * N)) * l1;

      const clsMeanDev = cls.mean - full.mean;
      viSum += (count / N) * clsMeanDev * clsMeanDev;
    }

    delta[d] = deltaSum;
    S1[d] = yVar > 0 ? viSum / yVar : 0;
  }

  return { delta, S1 };
}
