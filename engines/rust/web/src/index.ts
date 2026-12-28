/**
 * The Rust kernels for a browser, behind the analyze functions of the jaxgsa studio.
 *
 * `initRust` loads the module once. The analyze functions are then synchronous and take and return
 * what the studio's functions of the same name do, in float64. Only `analyzeKucherenko` differs: it
 * takes plain arrays. Nothing falls back to another engine.
 *
 * All but `analyzeEfast` and `analyzeHsic` take the option `bootstrap` and then also return intervals.
 * The indices themselves are the same with and without it.
 */

import { CENTRES, FOLDS, kernelSurrogate, TOL_POWER, TOL_RESIDUAL, type KernelFitter } from "./kernelSurrogate.ts";
import { classEdges } from "./pawnEdges.ts";
import { shareOf, unitColumn } from "./unit.ts";

export { normalCdf } from "./unit.ts";

export type MarginalSpec =
  | { kind: "uniform"; low: number; high: number }
  | { kind: "gaussian"; mean: number; variance: number; low?: number; high?: number }
  | { kind: "categorical"; probs: number[] };

export interface ProblemSpec {
  names: string[];
  marginals: MarginalSpec[];
}

export interface PceDiagnostics {
  explainedVariance: number;
  cvRmse: number;
  stdY: number;
  /** The smallest part of a term that the terms before it leave unexplained. jaxgsa warns below 1e-9. */
  pivotShare: number;
  /** How far the total indices move with twice the ridge. jaxgsa warns above 1e-3. */
  ridgeSensitivity: number;
}

type Values = Float64Array | number[];
type Block = Float64Array | Int32Array | BigInt64Array | BigUint64Array;

interface Exports {
  memory: WebAssembly.Memory;
  jaxgsa_alloc(bytes: number, align: number): number;
  jaxgsa_free(at: number, bytes: number): void;
  __wasm_call_ctors?(): void;
  [kernel: `gsa_${string}`]: (...args: (number | bigint)[]) => number;
}

let started: Promise<void> | null = null;
let compiled: WebAssembly.Module | null = null;
let kernels: Exports | null = null;

/** Load the module once. `source` is its URL, or its bytes. */
export function initRust(source: string | URL | BufferSource): Promise<void> {
  started ??= load(source).catch((error: unknown) => {
    started = null;
    throw error;
  });

  return started;
}

async function load(source: string | URL | BufferSource): Promise<void> {
  let bytes: BufferSource;

  if (typeof source === "string" || source instanceof URL) {
    const answer = await fetch(source);

    if (!answer.ok) throw new Error(`rust: ${String(source)} answered ${answer.status}`);
    bytes = await answer.arrayBuffer();
  } else {
    bytes = source;
  }

  const { module, instance } = await WebAssembly.instantiate(bytes, {});
  compiled = module;
  kernels = start(instance);
}

function start(instance: WebAssembly.Instance): Exports {
  // SAFETY: web/build.py builds the module with these exports.
  const loaded = instance.exports as unknown as Exports;
  loaded.__wasm_call_ctors?.();

  return loaded;
}

// Plain loops: the `from` methods of typed arrays are about ten times slower on large inputs.
function column(x: Float64Array, d: number, k: number): Float64Array {
  const out = new Float64Array(x.length / d);

  for (let i = 0; i < out.length; i++) out[i] = x[i * d + k];

  return out;
}

function rowNumbers(n: number): Int32Array {
  const out = new Int32Array(n);

  for (let i = 0; i < n; i++) out[i] = i;

  return out;
}

function gather(values: Float64Array, map: Int32Array): Float64Array {
  const out = new Float64Array(map.length);

  for (let i = 0; i < out.length; i++) out[i] = values[map[i]];

  return out;
}

const floats = (values: Values) => (values instanceof Float64Array ? values : Float64Array.from(values));

/** Run a kernel on copies of the arrays. `outs`, the last arguments, are copied back. */
function call(name: `gsa_${string}`, args: (Block | number | bigint)[], ...outs: (Float64Array | Int32Array)[]): number {
  if (!kernels || !compiled) throw new Error("rust: call and await initRust first");
  const k = kernels;
  const blocks: [number, Block][] = [];

  try {
    const flat = [...args, ...outs].flatMap((a) => {
      if (typeof a !== "object") return [a];
      const at = k.jaxgsa_alloc(Math.max(a.byteLength, 1), 16) >>> 0;

      if (at === 0) throw new Error(`rust: ${name} is out of memory`);
      blocks.push([at, a]);

      return [at, a.length];
    });

    // The memory can move while it grows, so the views are made after the last allocation.
    for (const [at, a] of blocks) {
      new Uint8Array(k.memory.buffer, at, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    }

    const code = k[name](...flat);
    outs.forEach((out, i) => out.set(new (out instanceof Int32Array ? Int32Array : Float64Array)(k.memory.buffer, blocks[blocks.length - outs.length + i][0], out.length)));

    return code;
  } catch (error) {
    // After a trap the module's memory cannot be trusted, so the next call gets a new one.
    if (error instanceof WebAssembly.RuntimeError) {
      blocks.length = 0;
      kernels = start(new WebAssembly.Instance(compiled, {}));
      throw new Error(`rust: ${name} stopped (${error.message})`);
    }

    throw error;
  } finally {
    for (const [at, a] of blocks) k.jaxgsa_free(at, Math.max(a.byteLength, 1));
  }
}

function check(name: string, code: number): void {
  if (code !== 0) throw new Error(`rust: ${name} refused its arguments (code ${code})`);
}

function requireWhole(what: string, value: number, least: number, most = Infinity): void {
  if (Number.isInteger(value) && value >= least && value <= most) return;
  throw new Error(`${what} must be a whole number ${most < Infinity ? `from ${least} to ${most}` : `>= ${least}`}, got ${value}`);
}

function requireIndices(what: string, values: Int32Array, length: number): void {
  for (const at of values) if (at < 0 || at >= length) throw new Error(`${what} holds ${at}, outside 0 to ${length - 1}`);
}

/** The lowest and highest value. NaN if any value is NaN. */
function extremes(values: Float64Array): [number, number] {
  let [low, high] = [Infinity, -Infinity];

  for (let i = 0; i < values.length; i++) {
    const v = values[i];

    if (Number.isNaN(v)) return [NaN, NaN];

    if (v < low) low = v;

    if (v > high) high = v;
  }

  return [low, high];
}

/**
 * `y` times a power of 2 that brings a spread above 1 near 1, so that its squares do not overflow. It is
 * for an index that does not depend on the scale. A small spread stays: jaxgsa takes a variance that
 * vanishes for 0.
 */
function scaled(y: Float64Array): Float64Array {
  const [low, high] = extremes(y);
  // Half of the spread is finite for all finite values.
  const half = high / 2 - low / 2;

  if (!(half > 0 && half < Infinity)) return y;
  const exponent = Math.floor(Math.log2(half)) + 2;

  if (exponent <= 0) return y;
  const scale = 2 ** -Math.min(exponent, 1022);

  return y.map((v) => v * scale);
}

/**
 * `y` times the scale that jaxgsa uses for values so large that their squares can overflow, and that
 * scale. It is 1 for ordinary values. Divide a result with the unit of `y` by it.
 */
function limited(y: Float64Array): [Float64Array, number] {
  const large = y.some((v) => Number.isFinite(v) && Math.abs(v) > 2 ** 384);
  const scale = large ? 2 ** -640 : 1;

  return [large ? y.map((v) => v * scale) : y, scale];
}

/** Power of 2 that brings a spread into [0.5, 1), as in `_core.moments.power_of_two_scale`. */
function spreadScale(low: number, high: number): number {
  const spread = high - low;
  const half = high / 2 - low / 2;
  const useHalf = !Number.isFinite(spread) && Number.isFinite(half);
  const size = useHalf ? half : Number.isFinite(spread) ? spread : 0;

  if (!(size > 0)) return 1;
  const exponent = Math.min(1022, Math.max(-1023, Math.floor(Math.log2(size)) + 1 + (useHalf ? 1 : 0)));

  return 2 ** -exponent;
}

function variance(values: Float64Array): number {
  const mean = values.reduce((sum, v) => sum + v / values.length, 0);

  return values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length;
}

/** Rows of `x`, `(rows, d)`, checked against the outputs. */
function countRows(method: string, d: number, x: Float64Array, y: Float64Array): number {
  const n = x.length / d;

  if (!Number.isInteger(n) || n === 0) throw new Error(`${method}: x length ${x.length} is not a multiple of D=${d}`);

  if (y.length !== n) throw new Error(`${method}: x has ${n} rows but y has ${y.length} values`);

  return n;
}

// ---------------------------------------------------------------------------
// Bootstrap intervals
// ---------------------------------------------------------------------------

/** Percentile intervals from resamples of the rows, base points or trajectories, as in jaxgsa. */
export interface BootstrapOptions {
  resamples: number;
  /** A whole number of 0 or more. The same seed gives the same intervals. */
  seed: number;
  /** Confidence level, 0.95 by default. */
  level?: number;
  /** Called after each batch with the resamples finished so far. A worker can post the number while it calculates. */
  onDraws?: (done: number) => void;
}

/** One value per input. NaN where no draw of the index is usable. */
export interface Interval {
  low: Float64Array;
  high: Float64Array;
}

/** What a call with `bootstrap` returns besides the indices. */
export interface Intervals<Name extends string> {
  conf: Record<Name, Interval>;
  /** Draws that were NaN and were left out of an interval. */
  droppedDraws: number;
}

type Result<Fields, Name extends string> = Fields & Partial<Intervals<Name>>;
type Floats<Name extends string> = Record<Name, Float64Array>;

/** Numbers in the largest array of one batch of resamples: 16 MB of float64. */
const BATCH = 2 ** 21;

/** The stream of whole numbers below `n` that the resamples use: xoshiro128** from a splitmix32 seed. */
export function integers(seed: number, n: number): () => number {
  let state = (seed >>> 0) ^ Math.imul(Math.floor(seed / 2 ** 32), 0x9e3779b1);

  const word = () => {
    state = (state + 0x9e3779b9) | 0;
    let z = Math.imul(state ^ (state >>> 16), 0x21f0aaad);
    z = Math.imul(z ^ (z >>> 15), 0x735a2d97);

    return z ^ (z >>> 15);
  };

  let [a, b, c, d] = [word(), word(), word(), word()];

  return () => {
    const five = Math.imul(b, 5);
    const out = Math.imul((five << 7) | (five >>> 25), 9) >>> 0;
    const shifted = b << 9;
    c ^= a;
    d ^= b;
    b ^= c;
    a ^= d;
    c ^= shifted;
    d = (d << 11) | (d >>> 21);

    return Math.floor((out / 2 ** 32) * n);
  };
}

/** Fill `out` with random orders of `n` units, of which each keeps the first `keep`. `next` gives whole numbers below 2^32. */
function shuffled(out: Int32Array, keep: number, n: number, next: () => number): void {
  const all = rowNumbers(n);

  for (let from = 0; from < out.length; from += keep) {
    // Any start order is as good as another.
    for (let k = 0; k < keep; k++) {
      const at = k + Math.floor((next() / 2 ** 32) * (n - k));
      [all[k], all[at]] = [all[at], all[k]];
    }

    out.set(all.subarray(0, keep), from);
  }
}

/**
 * Draw `n` of `n` units with replacement, or `keep` different ones, `resamples` times, and return `width` values of each resample.
 *
 * `draw` gets `count` resamples as unit numbers, `(count, keep)`, and returns their values, `(count, width)`.
 * `size` is how many numbers one resample needs in its largest array. It sets `count`, so the memory
 * does not grow with the number of resamples.
 */
function resample(
  { resamples, seed, level = 0.95, onDraws }: BootstrapOptions,
  n: number,
  width: number,
  size: number,
  draw: (units: Int32Array, count: number) => Float64Array,
  keep?: number,
): Float64Array {
  if (!Number.isInteger(resamples) || resamples < 1) throw new Error(`bootstrap: resamples must be a whole number >= 1, got ${resamples}`);

  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error(`bootstrap: seed must be a whole number >= 0, got ${seed}`);

  if (!(level > 0 && level < 1)) throw new Error(`bootstrap: level must be between 0 and 1, got ${level}`);
  const next = integers(seed, keep === undefined ? n : 2 ** 32);
  const out = new Float64Array(resamples * width);
  const most = Math.max(1, Math.floor(BATCH / Math.max(size, n)));

  for (let from = 0; from < resamples; from += most) {
    const count = Math.min(most, resamples - from);
    const units = new Int32Array(count * (keep ?? n));

    if (keep === undefined) {
      for (let i = 0; i < units.length; i++) units[i] = next();
    } else {
      shuffled(units, keep, n, next);
    }

    out.set(draw(units, count), from * width);
    onDraws?.(from + count);
  }

  return out;
}

/** The intervals of `d` values per name, from the draws of {@link resample}. NaN draws are left out. */
function intervals<Name extends string>(
  { resamples, level = 0.95 }: BootstrapOptions,
  draws: Float64Array,
  names: readonly Name[],
  d: number,
  offset = 0,
): Intervals<Name> {
  let droppedDraws = 0;

  const conf = names.map((name, q): [Name, Interval] => {
    const [low, high] = [new Float64Array(d), new Float64Array(d)];

    for (let k = 0; k < d; k++) {
      // Sorting moves NaN to the end.
      const own = column(draws, draws.length / resamples, offset + q * d + k).sort();
      let kept = resamples;

      while (kept > 0 && Number.isNaN(own[kept - 1])) kept--;

      if (kept > 0) droppedDraws += resamples - kept;
      low[k] = percentile(own, kept, (1 - level) / 2);
      high[k] = percentile(own, kept, (1 + level) / 2);
    }

    return [name, { low, high }];
  });

  // SAFETY: `conf` has one entry per name.
  return { conf: Object.fromEntries(conf) as Record<Name, Interval>, droppedDraws };
}

/** Resampling raises an index that cannot be negative, so the draws of each value move until their mean is the estimate. */
function centreDraws(draws: Float64Array, width: number, estimate: Float64Array): void {
  for (let k = 0; k < estimate.length; k++) {
    const used = column(draws, width, k).filter((v) => !Number.isNaN(v));
    const shift = used.reduce((sum, v) => sum + v, 0) / used.length - estimate[k];

    for (let i = k; i < draws.length; i += width) draws[i] -= shift;
  }
}

/** The linear-interpolation percentile of the first `kept` sorted values, NumPy's default. */
function percentile(sorted: Float64Array, kept: number, share: number): number {
  if (kept === 0) return NaN;
  const at = share * (kept - 1);
  const below = Math.floor(at);
  const low = sorted[below];

  return below + 1 < kept ? low + (at - below) * (sorted[below + 1] - low) : low;
}

/** How often each resample drew each unit, `(count, n)`. */
function tally(units: Int32Array, n: number): Float64Array {
  const out = new Float64Array(units.length);

  for (let i = 0; i < units.length; i++) out[i - (i % n) + units[i]] += 1;

  return out;
}

// ---------------------------------------------------------------------------
// Sobol
// ---------------------------------------------------------------------------

export interface AnalyzeSobolOptions {
  calcSecondOrder?: boolean;
  baseN?: number;
  /** Maps each row of the Saltelli design to its output in `y`. */
  expandedToUnique?: Int32Array;
  bootstrap?: BootstrapOptions;
}

/** `_standardize_outputs` of the JAX engine, so one huge row cannot leave a finite wrong index. */
function standardize(values: Float64Array): Float64Array {
  const n = values.length;
  const scaledValues = scaled(values);
  const mean = scaledValues.reduce((sum, v) => sum + v / n, 0);
  const centred = scaledValues.map((v) => v - mean);
  const spread = variance(centred);
  const constant = values.every((v) => v === values[0]);
  const scale = constant || spread === 0 ? 1 : Math.sqrt(spread);

  return centred.map((v) => v / scale);
}

/** S1 and ST (`saltelli-jansen`) of a design with `(D + 2)` rows per base point. */
export function analyzeSobol(y: Values, nParams: number, options: AnalyzeSobolOptions = {}): Result<Floats<"S1" | "ST">, "S1" | "ST"> {
  if (options.calcSecondOrder) throw new Error("jaxgsa.sobol.analyze: calcSecondOrder=true is not supported yet");
  requireWhole("jaxgsa.sobol.analyze: nParams", nParams, 1);
  const map = options.expandedToUnique;
  const own = floats(y);

  if (map) requireIndices("jaxgsa.sobol.analyze: expandedToUnique", map, own.length);
  const expanded = standardize(map ? gather(own, map) : own);
  const n = expanded.length / (nParams + 2);

  if (!Number.isInteger(n) || n === 0) {
    throw new Error(`jaxgsa.sobol.analyze: n_expanded=${expanded.length} is not a multiple of step=${nParams + 2}`);
  }

  if (options.baseN !== undefined && options.baseN !== n) {
    throw new Error(`jaxgsa.sobol.analyze: baseN=${options.baseN} does not match the derived base_n=${n}`);
  }

  const out = new Float64Array(2 * nParams);
  check("sobol", call("gsa_point", [expanded, BigInt(n), BigInt(nParams), 1n, 0], out));

  const result = { S1: out.slice(0, nParams), ST: out.slice(nParams) };

  const boot = options.bootstrap;

  if (!boot) return result;
  const width = 2 * nParams;

  const all = resample(boot, n, width, n, (units, count) => {
    const draws = new Float64Array(width * count);
    check("sobol", call("gsa_draws", [expanded, BigInt(n), BigInt(nParams), 1n, 0, tally(units, n)], draws));
    const turned = new Float64Array(draws.length);

    for (let i = 0; i < count; i++) for (let q = 0; q < width; q++) turned[i * width + q] = draws[q * count + i];

    return turned;
  });

  return { ...result, ...intervals(boot, all, ["S1", "ST"], nParams) };
}

// ---------------------------------------------------------------------------
// Borgonovo
// ---------------------------------------------------------------------------

export interface BorgonovoOptions {
  gridSize?: number;
  bandwidth?: number | null;
  nClasses?: number | null;
  bootstrap?: BootstrapOptions;
}

/** Row numbers in ascending order of input `k`, NaN last; equal values keep their order. */
function rowOrder(x: Float64Array, d: number, k: number): Int32Array {
  const own = column(x, d, k);

  return rowNumbers(own.length).sort((a, b) => {
    if (own[a] < own[b]) return -1;

    return own[a] > own[b] ? 1 : +Number.isNaN(own[a]) - +Number.isNaN(own[b]);
  });
}

/**
 * The rows of each input in ascending order, cut into `m` classes whose sizes differ by one at most.
 *
 * `members`, `(d, m, width)`, holds the rows of each class and `counts`, `(d, m)`, how many there are.
 * `places` holds the place of each row's value among the distinct values of an input. `draw` returns
 * the members for `count` resamples. A resample keeps the class sizes and the drawn order of equal values.
 */
function classLayout(x: Float64Array, d: number, m: number) {
  const n = x.length / d;
  const edges = Array.from({ length: m + 1 }, (_, c) => Math.floor((c * n) / m));
  const width = Math.max(...edges.slice(1).map((edge, c) => edge - edges[c]));
  const counts = Int32Array.from({ length: d * m }, (_, k) => edges[(k % m) + 1] - edges[k % m]);
  const members = new Int32Array(d * m * width);
  const places: Int32Array[] = [];

  const cut = (order: Int32Array, out: Int32Array, from: number) => {
    for (let c = 0; c < m; c++) out.set(order.subarray(edges[c], edges[c + 1]), from + c * width);
  };

  for (let k = 0; k < d; k++) {
    const order = rowOrder(x, d, k);
    const place = new Int32Array(n);

    for (let i = 1; i < n; i++) {
      const [below, own] = [x[order[i - 1] * d + k], x[order[i] * d + k]];
      place[order[i]] = place[order[i - 1]] + (below === own || (Number.isNaN(below) && Number.isNaN(own)) ? 0 : 1);
    }

    places.push(place);
    cut(order, members, k * m * width);
  }

  const draw = (units: Int32Array, count: number) => {
    const out = new Int32Array(count * members.length);
    const start = new Int32Array(n + 1);
    const order = new Int32Array(n);

    for (let i = 0; i < count; i++) {
      const rows = units.subarray(i * n, (i + 1) * n);

      for (let k = 0; k < d; k++) {
        const place = places[k];
        start.fill(0);

        for (let j = 0; j < n; j++) start[place[rows[j]] + 1]++;

        for (let v = 0; v < n; v++) start[v + 1] += start[v];

        for (let j = 0; j < n; j++) order[start[place[rows[j]]]++] = rows[j];
        cut(order, out, (i * d + k) * m * width);
      }
    }

    return out;
  };

  return { places, members, counts, draw };
}

/** Refuse an output of 2 to 20 values that each repeat 5 times or more on average: it has no density. */
function requireContinuous(y: Float64Array): void {
  const seen = new Set<number>();

  for (let i = 0; i < y.length && seen.size <= 20; i++) seen.add(y[i]);

  if (seen.size > 1 && seen.size <= 20 && seen.size * 5 <= y.length) {
    throw new Error(`borgonovo: the output takes only ${seen.size} distinct values, and delta needs a continuous output`);
  }
}

export function analyzeBorgonovo(problem: ProblemSpec, x: Values, y: Values, options: BorgonovoOptions = {}): Result<Floats<"delta" | "S1">, "delta" | "S1"> {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("borgonovo", d, xs, ys);

  if (problem.marginals.some(({ kind }) => kind === "categorical")) throw new Error("borgonovo: categorical inputs are not supported");
  const [gridSize, bandwidth] = [options.gridSize ?? 100, options.bandwidth ?? null];
  requireWhole("borgonovo: gridSize", gridSize, 2);

  if (bandwidth !== null && !(bandwidth > 0 && bandwidth < Infinity)) throw new Error(`borgonovo: bandwidth must be above 0, got ${bandwidth}`);
  requireContinuous(ys);
  const m = options.nClasses ?? Math.min(Math.ceil(n ** (2 / (7 + Math.tanh((1500 - n) / 500)))), 48);
  requireWhole("borgonovo: nClasses", m, 2, n);
  const { places, members, counts, draw } = classLayout(xs, d, m);
  // jaxgsa takes a variance below the normal numbers for 0, and the indices of a constant output are 0.
  const still = variance(ys) < 2 ** -1022;
  const constant = places.map((place) => still || place.every((v) => v === 0));

  const step = 2 * d + 2;

  const outputs = scaled(ys);

  /** Delta and S1 of `count` samples, then whether the sample is constant and one unused number. */
  const run = (rows: Int32Array, classes: Int32Array, count: number) => {
    const out = new Float64Array(count * step);
    const sizes = BigInt64Array.from({ length: count * counts.length }, (_, i) => BigInt(counts[i % counts.length]));
    const layout = BigUint64Array.of(BigInt(d), BigInt(d), BigInt(m), BigInt(members.length / counts.length));
    const settings = [BigInt(gridSize), bandwidth ?? NaN, 0.01, NaN];
    const shape = [n, 1, count, d].map(BigInt);
    check("borgonovo", call("gsa_borgonovo", [outputs, ...shape, rows, layout, classes, sizes, ...settings], out));

    for (let i = 0; i < count; i++) {
      for (let k = 0; k < d; k++) if (constant[k]) out[i * step + k] = out[i * step + d + k] = 0;
    }

    return out;
  };

  const out = run(rowNumbers(n), members, 1);
  const result = { delta: out.slice(0, d), S1: out.slice(d, 2 * d) };
  const boot = options.bootstrap;

  if (!boot) return result;

  const all = resample(boot, n, step, members.length, (units, count) => {
    const draws = run(units, draw(units, count), count);

    // A resample with one output value has no information, so it counts as the estimate.
    for (let i = 0; i < count; i++) if (draws[i * step + 2 * d] === 1) draws.set(out, i * step);

    return draws;
  });

  return { ...result, ...intervals(boot, all, ["delta", "S1"], d) };
}

// ---------------------------------------------------------------------------
// PAWN
// ---------------------------------------------------------------------------

export interface PawnOptions {
  nClasses?: number;
  statistic?: "median" | "max" | "mean";
  bootstrap?: BootstrapOptions;
}

/** The class of each value of an input: equal shares of its distribution, or `classes` when outside it. */
function classesOf(spec: MarginalSpec, values: Float64Array, classes: number): Int32Array {
  if (spec.kind === "categorical") throw new Error("pawn: categorical marginals are not yet ported");
  const share = shareOf(spec);
  const edges = classEdges(classes);
  const out = new Int32Array(values.length);

  for (let i = 0; i < out.length; i++) {
    const u = share(values[i]);

    if (!(u >= 0 && u <= 1)) {
      out[i] = classes;
      continue;
    }

    let k = Math.floor(u * classes);

    if (k >= classes) k = classes - 1;
    else if (u >= edges[k + 1]) k++;

    out[i] = k;
  }

  return out;
}

export function analyzePawn(problem: ProblemSpec, x: Values, y: Values, options: PawnOptions = {}): Result<Floats<"pawn">, "pawn"> {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("pawn", d, xs, ys);
  const classes = options.nClasses ?? 10;

  requireWhole("pawn: nClasses", classes, 2);
  const statistic = ["median", "max", "mean"].indexOf(options.statistic ?? "median");

  if (statistic < 0) throw new Error(`pawn: statistic must be "median", "max" or "mean", got ${options.statistic}`);
  const own = new Int32Array(d * n);

  for (let k = 0; k < d; k++) {
    own.set(classesOf(problem.marginals[k], column(xs, d, k), classes), k * n);
  }

  // A NaN or an infinity has no place in the order of the outputs, so every index is NaN.
  const usable = ys.every(Number.isFinite);

  const run = (rows: Int32Array, count: number) => {
    const out = new Float64Array(count * d);

    if (!usable) return out.fill(NaN);
    check("pawn", call("gsa_pawn", [ys, own, rows, BigInt(n), BigInt(classes), BigInt(statistic)], out));

    return out;
  };

  const pawn = run(rowNumbers(n), 1);
  const boot = options.bootstrap;

  if (!boot) return { pawn };
  const all = resample(boot, n, d, n, run);

  centreDraws(all, d, pawn);

  return { pawn, ...intervals(boot, all, ["pawn"], d) };
}

// ---------------------------------------------------------------------------
// Rank
// ---------------------------------------------------------------------------

/** The rows of `x`, one input after another, `(d, n)`. */
function byInput(x: Float64Array, d: number): Float64Array {
  const n = x.length / d;
  const out = new Float64Array(x.length);

  for (let k = 0; k < d; k++) out.set(column(x, d, k), k * n);

  return out;
}

/**
 * First-order indices from the order of the rows in each input. A resample keeps 80% of the rows, all
 * different: a row that is there twice would pair with itself.
 */
export function analyzeRank(problem: ProblemSpec, x: Values, y: Values, options: { bootstrap?: BootstrapOptions } = {}): Result<Floats<"S1">, "S1"> {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("rank", d, xs, ys);

  if (problem.marginals.some(({ kind }) => kind === "categorical")) throw new Error("rank: categorical inputs are not supported");

  if (n < 3) throw new Error(`rank: at least 3 rows are required, got ${n}`);
  const [inputs, outputs] = [byInput(xs, d), scaled(ys)];

  const run = (rows: Int32Array, count: number) => {
    const out = new Float64Array(count * d);
    check("rank", call("gsa_rank", [outputs, inputs, rows, BigInt(n), BigInt(rows.length / count), 2 ** -1022], out));

    return out;
  };

  const S1 = run(rowNumbers(n), 1);
  const boot = options.bootstrap;

  if (!boot) return { S1 };
  const m = Math.min(Math.max(Math.floor(0.8 * n), 2), n - 1);
  const all = resample(boot, n, d, n, run, m);
  const { conf, droppedDraws } = intervals(boot, all, ["S1"], d);
  const { low, high } = conf.S1;

  for (let k = 0; k < d; k++) {
    const used = column(all, d, k).filter((v) => !Number.isNaN(v));
    const mean = used.reduce((sum, v) => sum + v, 0) / used.length;
    // A smaller sample has a larger bias, so the gap to the mean of the resamples measures it. The
    // interval covers the one around the estimate and the one around the estimate without its bias.
    const bias = ((mean - S1[k]) * m) / (n - m);
    const scale = Math.sqrt(m / (n - m));
    low[k] = S1[k] + scale * (low[k] - mean) - Math.max(bias, 0);
    high[k] = S1[k] + scale * (high[k] - mean) - Math.min(bias, 0);
  }

  return { S1, conf, droppedDraws };
}

// ---------------------------------------------------------------------------
// HSIC
// ---------------------------------------------------------------------------

export interface HsicOptions {
  permutations?: number;
  seed?: number;
  /** Times the median distance between two values, which sets the width of the kernels. */
  bandwidth?: number;
}

/** The smallest usable HSIC of a variable with itself. Below it, the kernel is mostly rounding error. */
const LEAST_HSIC = (32 * Number.EPSILON) ** 2;

/**
 * The dependence of an output on each input: R2-HSIC, the total index T, and the p-value of a
 * permutation test. It compares all pairs of rows. There is no bootstrap, as in jaxgsa.
 */
export function analyzeHsic(problem: ProblemSpec, x: Values, y: Values, options: HsicOptions = {}): Floats<"R2" | "T" | "p_values"> {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("hsic", d, xs, ys);
  const { permutations: b = 200, seed = 0, bandwidth = 1 } = options;
  requireWhole("hsic: permutations", b, 1);
  requireWhole("hsic: seed", seed, 0);

  if (n < 4) throw new Error(`hsic: at least 4 rows are required, got ${n}`);

  if (!(bandwidth > 0 && bandwidth < Infinity)) throw new Error(`hsic: bandwidth must be above 0, got ${bandwidth}`);
  const inputs = new Float64Array(d * n);
  problem.marginals.forEach((spec, k) => inputs.set(unitColumn(spec, xs, d, k), k * n));
  const [R2, T, pValues] = [new Float64Array(d), new Float64Array(d), new Float64Array(d)];
  const result = { R2, T, p_values: pValues };

  // The indices of an output without variance are NaN.
  if (!(variance(ys) >= 2 ** -1022)) {
    for (const values of Object.values(result)) values.fill(NaN);

    return result;
  }

  const scale = spreadScale(...extremes(ys));
  const orders = new Int32Array(b * n);
  shuffled(orders, n, n, integers(seed, 2 ** 32));
  const out = new Float64Array(4 * d + 2);
  check("hsic", call("gsa_hsic", [ys.map((v) => v * scale), inputs, orders, ...[n, d, 1, b].map(BigInt), bandwidth ** 2], out));
  const [full, own] = out.subarray(3 * d);

  for (let k = 0; k < d; k++) {
    const [together, reached, without, self] = [out[k], out[d + k], out[2 * d + k], out[3 * d + 2 + k]];
    const [low, high] = extremes(inputs.subarray(k * n, (k + 1) * n));
    const lost = own < LEAST_HSIC || self < LEAST_HSIC;
    R2[k] = low === high ? 0 : lost ? NaN : together / (Math.sqrt(self) * Math.sqrt(own));
    T[k] = Math.abs(full) < Number.EPSILON ? NaN : 1 - without / full;
    pValues[k] = lost && low !== high ? NaN : (reached + 1) / (b + 1);
  }

  return result;
}

// ---------------------------------------------------------------------------
// Optimal transport
// ---------------------------------------------------------------------------

export interface OptimalTransportOptions {
  nClasses?: number;
  bootstrap?: BootstrapOptions;
}

type Transport = "ot" | "advective" | "diffusive" | "S1";

const TRANSPORT_PARTS = ["ot", "advective", "diffusive"] as const;

/** Equal classes of the rows of each input, `m` per input. */
function transportClasses(problem: ProblemSpec, x: Float64Array, n: number, nClasses?: number) {
  if (problem.marginals.some(({ kind }) => kind === "categorical")) throw new Error("optimal transport: categorical inputs are not supported");
  const m = nClasses ?? Math.min(25, Math.floor(n / 2));
  requireWhole("optimal transport: nClasses", m, 2, Math.floor(n / 2));

  return { m, ...classLayout(x, problem.names.length, m) };
}

/**
 * The indices from `run`, which returns the three indices of `count` samples, then whether a sample is
 * constant. `size` is how many numbers one resample needs in its largest array.
 */
function transportResult(
  n: number,
  d: number,
  size: number,
  boot: BootstrapOptions | undefined,
  run: (rows: Int32Array | null, count: number) => Float64Array,
): Result<Floats<Transport>, Transport> {
  // S1 divides by the variance with n and not n - 1.
  const toS1 = (values: Float64Array) => values.map((v) => ((2 * n) / (n - 1)) * v);
  const out = run(null, 1);
  const [ot, advective, diffusive] = [0, 1, 2].map((q) => out.slice(q * d, (q + 1) * d));
  const result = { ot, advective, diffusive, S1: toS1(advective) };

  if (!boot) return result;
  const step = 3 * d + 1;

  const all = resample(boot, n, step, size, (units, count) => {
    const draws = run(units, count);

    // A resample with one output value has no information, so it counts as the estimate.
    for (let i = 0; i < count; i++) if (draws[i * step + 3 * d] === 1) draws.set(out, i * step);

    return draws;
  });

  centreDraws(all, step, out.subarray(0, 3 * d));
  const { conf, droppedDraws } = intervals(boot, all, TRANSPORT_PARTS, d);
  const { low, high } = conf.advective;

  return { ...result, conf: { ...conf, S1: { low: toS1(low), high: toS1(high) } }, droppedDraws };
}

/** The transport indices of one output (`mode="univariate"`). `ot` is `advective` plus `diffusive`. */
export function analyzeOptimalTransport(problem: ProblemSpec, x: Values, y: Values, options: OptimalTransportOptions = {}): Result<Floats<Transport>, Transport> {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("optimal transport", d, xs, ys);
  const { m, members, counts, draw } = transportClasses(problem, xs, n, options.nClasses);
  // jaxgsa takes a variance below the normal numbers for 0, and the indices of a constant output are 0.
  const still = variance(ys) < 2 ** -1022;
  const scale = spreadScale(...extremes(ys));
  const outputs = ys.map((v) => v * scale);

  return transportResult(n, d, members.length, options.bootstrap, (rows, count) => {
    const out = new Float64Array(count * (3 * d + 1));

    if (still) return out;
    const sizes = Int32Array.from({ length: count * counts.length }, (_, i) => counts[i % counts.length]);
    const classes = rows ? draw(rows, count) : members;
    check("optimal transport", call("gsa_ot1d", [outputs, rows ?? rowNumbers(n), classes, sizes, ...[n, d, m].map(BigInt)], out));

    return out;
  });
}

export interface JointTransportOptions extends OptimalTransportOptions {
  /** The regularisation, relative to twice the total variance. */
  epsilon?: number;
  maxIter?: number;
  /** Largest error of the class weights at which a solve stops. */
  tol?: number;
}

export type JointTransport = Result<Floats<Transport>, Transport> & {
  solves: number;
  /** Solves that stopped at `maxIter` with an error above `tol`. */
  unsolved: number;
};

/**
 * The transport indices of several outputs taken together as one point per row. With all outputs it
 * is `mode="multivariate"`, with the times of one output `mode="trajectory"`. Each output is divided
 * by its standard deviation.
 */
export function analyzeJointTransport(problem: ProblemSpec, x: Values, ys: Values[], options: JointTransportOptions = {}): JointTransport {
  const [xs, outputs, d] = [floats(x), ys.map(floats), problem.names.length];

  if (outputs.length === 0) throw new Error("optimal transport: at least one output is required");
  const n = countRows("optimal transport", d, xs, outputs[0]);

  for (const y of outputs) countRows("optimal transport", d, xs, y);
  const { m, members, counts, draw } = transportClasses(problem, xs, n, options.nClasses);
  const { epsilon = 0.03, maxIter = 2000, tol = 1e-9 } = options;
  const z = new Float64Array(n * outputs.length);

  outputs.forEach((y, e) => z.set(y, e * n));
  // A constant output adds nothing to a distance.
  const factors = Float64Array.from(outputs, (y) => (variance(y) < 2 ** -1022 ? 0 : spreadScale(...extremes(y))));
  let [solves, unsolved] = [0, 0];

  // One resample per call, so that a caller hears of each one.
  const result = transportResult(n, d, BATCH, options.bootstrap, (rows) => {
    const classes = rows ? draw(rows, 1) : members;
    const [found, scale] = [new Float64Array(3 * d * m), new Float64Array(1)];
    const settings = [...[n, maxIter, 1].map(BigInt), 1, epsilon, tol, 2 ** -1022];
    check("optimal transport", call("gsa_ot", [z, factors, rows ?? rowNumbers(n), classes, counts, ...settings], found, scale));
    const out = new Float64Array(3 * d + 1);

    solves += d * m;
    unsolved += found.subarray(2 * d * m).filter((error) => !(error <= tol)).length;

    if (scale[0] === 0) {
      out[3 * d] = 1;

      return out;
    }

    for (let c = 0; c < d * m; c++) {
      const [k, cost, shift] = [Math.floor(c / m), found[c], found[d * m + c]];
      const weight = counts[c] / n / scale[0];
      out[k] += weight * cost;
      out[d + k] += weight * shift;
      out[2 * d + k] += weight * Math.max(cost - shift, 0);
    }

    return out;
  });

  return { ...result, solves, unsolved };
}

// ---------------------------------------------------------------------------
// Polynomial chaos and Shapley effects
// ---------------------------------------------------------------------------

export interface PceFitOptions {
  order?: number;
  /** Added to the diagonal of the Gram matrix. Left out, it follows the design as in jaxgsa. */
  ridge?: number;
  fitRatio?: number;
  diagnostics?: boolean;
  bootstrap?: BootstrapOptions;
}

/** Terms of total degree `degree` or less in `d` inputs. */
function termCount(d: number, degree: number): number {
  let count = 1;

  for (let i = 1; i <= degree; i++) count = (count * (d + i)) / i;

  return Math.round(count);
}

/** Degrees of each term, `(terms, d)`, by total degree and then in ascending order. */
function multiIndex(d: number, degree: number): Int32Array {
  const out = new Int32Array(termCount(d, degree) * d);
  const own = new Int32Array(d);
  let at = 0;

  const fill = (k: number, left: number) => {
    if (k === d - 1) {
      own[k] = left;
      out.set(own, at);
      at += d;

      return;
    }

    for (let v = 0; v <= left; v++) {
      own[k] = v;
      fill(k + 1, left - v);
    }
  };

  for (let total = 0; total <= degree; total++) fill(0, total);

  return out;
}

/** Inputs on the domain of their polynomials: [-1, 1] for uniform, standard normal for gaussian. */
function reference(problem: ProblemSpec, x: Float64Array) {
  const d = problem.names.length;
  const out = new Float64Array(x.length);

  const hermite = Int32Array.from(problem.marginals, (spec, k) => {
    if (spec.kind === "categorical") {
      throw new Error(`pce: parameter "${problem.names[k]}" is categorical; no polynomial family exists for it`);
    }

    if (spec.kind === "gaussian" && (spec.low !== undefined || spec.high !== undefined)) {
      throw new Error(`pce: parameter "${problem.names[k]}" is a truncated gaussian, which is not yet ported`);
    }

    const [shift, scale] =
      spec.kind === "uniform"
        ? [(spec.low + spec.high) / 2, (spec.high - spec.low) / 2]
        : [spec.mean, Math.sqrt(spec.variance)];

    for (let i = k; i < x.length; i += d) out[i] = (x[i] - shift) / scale;

    return spec.kind === "gaussian" ? 1 : 0;
  });

  return { out, hermite };
}

/**
 * Refuse an input that is constant, or that equals a linear combination of the inputs before it to within
 * rounding. A fit cannot tell such inputs apart.
 */
function requireIndependent(method: string, problem: ProblemSpec, x: Float64Array): void {
  const { names } = problem;
  const n = x.length / names.length;
  const basis: Float64Array[] = [];

  for (const [k, name] of names.entries()) {
    const own = column(x, names.length, k);
    const [low, high] = extremes(own);

    if (low === high) throw new Error(`${method}: input "${name}" has the same value in every row`);
    const mean = own.reduce((sum, v) => sum + v, 0) / n;
    const rest = own.map((v) => v - mean);
    const size = length(rest);
    // Twice, so that rounding in the first pass does not count as a part of its own.
    for (const line of [...basis, ...basis]) {
      let along = 0;

      for (let i = 0; i < n; i++) along += line[i] * rest[i];

      for (let i = 0; i < n; i++) rest[i] -= along * line[i];
    }

    const left = length(rest);

    if (left < size * Math.min((100 * 2 ** -52 * length(own)) / size, 1e-3)) {
      throw new Error(`${method}: input "${name}" is a linear combination of the inputs before it`);
    }

    basis.push(rest.map((v) => v / left));
  }
}

function length(values: Float64Array): number {
  let sum = 0;

  for (let i = 0; i < values.length; i++) sum += values[i] * values[i];

  return Math.sqrt(sum);
}

/** S1, ST and Shapley effects of one output, from one fit. */
export interface PceResult {
  S1: Float64Array;
  ST: Float64Array;
  Sh: Float64Array;
  /** The degree that was fitted. A small sample lowers the one asked for. */
  order: number;
  diagnostics: PceDiagnostics;
  conf?: Intervals<"S1" | "ST" | "Sh">["conf"];
  droppedDraws?: number;
  /** Draws whose fit is unreliable: a `pivotShare` below 1e-9 or a `ridgeSensitivity` above 1e-3. */
  weakDraws?: number;
}

/**
 * Fit every output of one design. `ys` holds one array per output. The outputs share the costly part of
 * the fit, and the result serves both the PCE and the Shapley method.
 */
export function analyzePceOutputs(
  problem: ProblemSpec,
  x: Values,
  ys: Values[],
  options: Omit<PceFitOptions, "diagnostics"> = {},
): PceResult[] {
  const [xs, d] = [floats(x), problem.names.length];

  if (ys.length === 0) return [];
  const n = xs.length / d;

  if (!Number.isInteger(n) || n === 0) throw new Error(`pce: x length ${xs.length} is not a multiple of D=${d}`);
  const outputs = new Float64Array(ys.length * n);
  const scales: number[] = [];

  for (const [q, y] of ys.entries()) {
    if (y.length !== n) throw new Error(`pce: x has ${n} rows but output ${q} of ys has ${y.length} values`);
    const [values, scale] = limited(floats(y));
    outputs.set(values, q * n);
    scales.push(scale);
  }

  const { out: inputs, hermite } = reference(problem, xs);
  const [fitRatio, ridge] = [options.fitRatio ?? 0.5, options.ridge ?? null];
  const most = Math.floor(fitRatio * n);
  let order = options.order ?? 3;
  requireWhole("pce: order", order, 1);

  if (!(fitRatio >= 0 && fitRatio <= 1)) throw new Error(`pce: fitRatio must be from 0 to 1, got ${fitRatio}`);

  if (ridge !== null && !(ridge >= 0 && ridge < Infinity)) throw new Error(`pce: ridge must be 0 or more, got ${ridge}`);

  if (d + 1 > most) throw new Error(`pce: fitRatio=${fitRatio} and ${n} rows cannot fit the ${d + 1} terms of order 1`);

  while (order > 1 && termCount(d, order) > most) order -= 1;

  if (!xs.every(Number.isFinite)) throw new Error("pce: x holds a value that is not finite");
  requireIndependent("pce", problem, xs);
  const width = 3 * d + 5;
  const terms = termCount(d, order);
  const boot = options.bootstrap;
  const out = new Float64Array(ys.length * width);
  const index = multiIndex(d, order);
  const args = [inputs, outputs, hermite, index, BigInt(order), ridge ?? NaN];
  const code = call("gsa_surrogate", args, out);

  if (code === 2) throw new Error("pce: the inputs do not determine the polynomial terms. Add runs or lower the order.");
  check("pce", code);
  const step = 3 * d + 1;
  // Every output sees the same resamples, so they share the costly part of each refit.
  const all =
    boot &&
    resample(boot, n, ys.length * step, Math.max(terms, ys.length) * Math.max(terms, step), (units, count) => {
      const draws = new Float64Array(count * ys.length * step);
      check("pce", call("gsa_surrogate_draws", [...args, units], draws));

      return draws;
    });

  return ys.map((_, q) => {
    const own = out.subarray(q * width, (q + 1) * width);
    const [explainedVariance, cvRmse, stdY, pivotShare, ridgeSensitivity] = own.subarray(3 * d);

    return {
      S1: own.slice(0, d),
      ST: own.slice(d, 2 * d),
      Sh: own.slice(2 * d, 3 * d),
      order,
      diagnostics: { explainedVariance, cvRmse: cvRmse / scales[q], stdY: stdY / scales[q], pivotShare, ridgeSensitivity },
      ...(boot && all && {
        ...intervals(boot, all, ["S1", "ST", "Sh"], d, q * step),
        weakDraws: column(all, ys.length * step, q * step + 3 * d).reduce((sum, v) => sum + v, 0),
      }),
    };
  });
}

/** Shapley effects of the same fit as {@link analyzePce}, with its S1 and ST. */
export function analyzeShapleyPce(problem: ProblemSpec, x: Values, y: Values, options: PceFitOptions = {}) {
  const [{ diagnostics, ...result }] = analyzePceOutputs(problem, x, [y], options);

  return { ...result, diagnostics: options.diagnostics ? diagnostics : undefined };
}

export function analyzePce(
  problem: ProblemSpec,
  x: Values,
  y: Values,
  options: PceFitOptions = {},
): Result<Pick<PceResult, "S1" | "ST" | "order" | "weakDraws"> & { diagnostics?: PceDiagnostics }, "S1" | "ST"> {
  const { S1, ST, order, diagnostics, conf, weakDraws, droppedDraws: dropped = 0 } = analyzeShapleyPce(problem, x, y, options);

  if (!conf) return { S1, ST, order, diagnostics };
  // A failed refit drops the draws of all three indices, and this function returns two.
  const droppedDraws = (dropped * 2) / 3;

  return { S1, ST, order, diagnostics, conf: { S1: conf.S1, ST: conf.ST }, droppedDraws, weakDraws };
}

// ---------------------------------------------------------------------------
// HDMR
// ---------------------------------------------------------------------------

/** Cubic B-splines on two intervals: 5 for each input, and their 25 products for each pair of inputs. */
const [INTERVALS, SPLINES] = [2, 5];
/** The ridge of the fit, over the mean square of a column. */
const HDMR_RIDGE = 1e-6;
/** Most passes over the inputs in the fit of the first order. */
const SWEEPS = 100;

/** How well the sum of all terms matches the output, on the rows of the fit. */
export interface HdmrDiagnostics {
  explainedVariance: number;
  /** The sum of S over all terms. */
  total: number;
  rmse: number;
  stdY: number;
}

export interface HdmrResult {
  S1: Float64Array;
  ST: Float64Array;
  diagnostics: HdmrDiagnostics;
  conf?: Intervals<"S1" | "ST">["conf"];
  droppedDraws?: number;
}

/** The coefficients of all pairs of `d` inputs. The Rust kernel needs as many rows. */
const pairColumns = (d: number) => SPLINES ** 2 * ((d * (d - 1)) / 2);

/**
 * Fit a sum of one curve per input and one surface per pair of inputs, and read the variance shares off
 * it. `ys` holds one array per output. All outputs share the costly part of the fit.
 */
export function analyzeHdmrOutputs(problem: ProblemSpec, x: Values, ys: Values[], options: { bootstrap?: BootstrapOptions } = {}): HdmrResult[] {
  const [xs, d, m] = [floats(x), problem.names.length, ys.length];

  if (m === 0) return [];
  const n = countRows("hdmr", d, xs, floats(ys[0]));
  const [pairs, least] = [(d * (d - 1)) / 2, SPLINES ** Math.min(2, d) + 1];

  if (n < least) throw new Error(`hdmr: at least ${least} rows are required, got ${n}`);

  if (n < pairColumns(d)) throw new Error(`hdmr: the Rust engine needs at least ${pairColumns(d)} rows for ${d} inputs, got ${n}`);

  if (!xs.every(Number.isFinite)) throw new Error("hdmr: x holds a value that is not finite");
  requireIndependent("hdmr", problem, xs);
  const outputs = new Float64Array(n * m);

  for (const [o, y] of ys.entries()) {
    if (y.length !== n) throw new Error(`hdmr: x has ${n} rows but output ${o} of ys has ${y.length} values`);

    for (let i = 0; i < n; i++) outputs[i * m + o] = y[i];
  }

  const unit = new Float64Array(n * d);

  for (const [k, spec] of problem.marginals.entries()) {
    const own = unitColumn(spec, xs, d, k);

    for (let i = 0; i < n; i++) unit[i * d + k] = own[i];
  }

  const [columns, terms] = [SPLINES * d + pairColumns(d), d + pairs];
  // The kernels make the products for the pairs themselves.
  const bases = new Float64Array(n * SPLINES * d);
  check("hdmr", call("gsa_hdmr_basis", [unit, ...[n, d, INTERVALS].map(BigInt)], bases));
  const sizes = [n, m, d, SPLINES, SWEEPS].map(BigInt);
  const [coefficients, out] = [new Float64Array(columns * m), new Float64Array(4 * m * terms + 5 * m)];
  const code = call("gsa_hdmr_fit", [outputs, bases, ...sizes, HDMR_RIDGE, 0], coefficients, out);

  if (code === 2) throw new Error("hdmr: the rows do not determine the terms. Add rows.");
  check("hdmr", code);

  /** S1 and ST of every output, from the shares of its terms: `own` alone, and `all` with what the terms share. */
  const indices = (found: Float64Array, to: Float64Array) => {
    for (let o = 0; o < m; o++) {
      const [own, all] = [found.subarray(o * terms), found.subarray((m + o) * terms)];
      const [S1, ST] = [to.subarray(2 * o * d), to.subarray((2 * o + 1) * d)];

      for (let j = 0; j < d; j++) [S1[j], ST[j]] = [own[j], all[j]];

      for (let j = 0, t = d; j < d; j++) {
        for (let l = j + 1; l < d; l++, t++) {
          ST[j] += all[t];
          ST[l] += all[t];
        }
      }
    }
  };

  const estimate = new Float64Array(2 * m * d);
  indices(out, estimate);
  const boot = options.bootstrap;

  const draws = boot && resample(boot, n, 2 * m * d, columns ** 2 / 4, (rows, count) => {
    const width = 2 * m * terms + 1;
    const found = new Float64Array(count * width);
    check("hdmr", call("gsa_hdmr", [outputs, bases, rows, ...sizes, HDMR_RIDGE], found));
    const own = new Float64Array(count * 2 * m * d);

    for (let r = 0; r < count; r++) indices(found.subarray(r * width, (r + 1) * width), own.subarray(r * 2 * m * d, (r + 1) * 2 * m * d));

    return own;
  });

  if (draws) centreDraws(draws, 2 * m * d, estimate);
  const last = out.subarray(4 * m * terms);

  return ys.map((_, o) => {
    const [squares, left, scale] = [last[m + o], last[3 * m + o], last[4 * m + o]];
    const total = out.subarray((m + o) * terms, (m + o + 1) * terms).reduce((sum, v) => sum + v, 0);

    return {
      S1: estimate.slice(2 * o * d, (2 * o + 1) * d),
      ST: estimate.slice((2 * o + 1) * d, (2 * o + 2) * d),
      diagnostics: { explainedVariance: Number.isNaN(total) ? NaN : 1 - left / squares, total, rmse: Math.sqrt(left / n) / scale, stdY: Math.sqrt(squares / n) / scale },
      ...(boot && draws && intervals(boot, draws, ["S1", "ST"], d, 2 * o * d)),
    };
  });
}

// ---------------------------------------------------------------------------
// VKOGA

const kernelFitter: KernelFitter = {
  crossValidate: (x, y, fold, gammas, ridges) => {
    const errors = new Float64Array(gammas.length * FOLDS * ridges.length);
    check("vkoga", call("gsa_vkoga_cv", [x, y, fold, gammas, ridges, BigInt(FOLDS), BigInt(Math.min(CENTRES, y.length)), 1n, TOL_POWER, TOL_RESIDUAL], errors));

    return errors;
  },
  fit: (x, y, gamma, ridge) => {
    const most = Math.min(CENTRES, y.length);
    const [picks, coefficients] = [new Int32Array(most), new Float64Array(most)];
    check("vkoga", call("gsa_vkoga_fit", [x, y, BigInt(y.length), gamma, ridge, TOL_POWER, TOL_RESIDUAL], picks, coefficients));
    const count = picks.filter((row) => row >= 0).length;

    return { picks: picks.subarray(0, count), coefficients: coefficients.subarray(0, count) };
  },
};

/** What VKOGA found out about its fit. The errors have the units of the output. */
export interface VkogaDiagnostics {
  /** The error on rows that the fit has not seen, in 10 parts. */
  cvRmse: number;
  stdY: number;
  /** How narrow the bumps are: a bump is `exp(-gamma |u - centre|^2)`, with the inputs from 0 to 1. */
  gamma: number;
  ridge: number;
}

/**
 * S1 and ST from a smooth function made of Gaussian bumps (VKOGA), for independent inputs. jaxgsa
 * calls them `S_TC` and `S_TU`. The search over the widths of the bumps takes most of the time.
 */
export function analyzeVkoga(problem: ProblemSpec, x: Values, y: Values, options: { bootstrap?: BootstrapOptions } = {}): Result<Floats<"S1" | "ST">, "S1" | "ST"> & { diagnostics: VkogaDiagnostics } {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("vkoga", d, xs, ys);

  if (d < 2) throw new Error("vkoga: at least 2 inputs are required");

  if (n < FOLDS) throw new Error(`vkoga: at least ${FOLDS} rows are required, got ${n}`);

  if (!xs.every(Number.isFinite)) throw new Error("vkoga: x holds a value that is not finite");
  requireIndependent("vkoga", problem, xs);
  const unit = new Float64Array(n * d);

  for (const [k, spec] of problem.marginals.entries()) unit.set(unitColumn(spec, xs, d, k), k * n);
  const { indices, cvRmse, stdY, gamma, ridge } = kernelSurrogate(kernelFitter, unit, ys, spreadScale(...extremes(ys)));
  const estimate = indices(rowNumbers(n));
  const boot = options.bootstrap;

  // One resample at a time: each is a new fit.
  const draws = boot && resample(boot, n, 2 * d, BATCH, (rows) => {
    const { S1, ST } = indices(rows);

    return Float64Array.of(...S1, ...ST);
  });

  return { ...estimate, diagnostics: { cvRmse, stdY, gamma, ridge }, ...(boot && draws && intervals(boot, draws, ["S1", "ST"], d)) };
}

// ---------------------------------------------------------------------------
// Morris, Kucherenko and eFAST
// ---------------------------------------------------------------------------

/** What {@link analyzeMorris} reads of the studio's Morris design. */
export interface MorrisDesign {
  expandedToUnique: Int32Array;
  nTrajectories: number;
  eeIdxAfter: Int32Array;
  eeIdxBefore: Int32Array;
  eeDelta: Float64Array;
  nParams: number;
}

export function analyzeMorris(
  design: MorrisDesign,
  y: Values,
  options: { bootstrap?: BootstrapOptions } = {},
): Result<Floats<"mu" | "mu_star" | "sigma">, "mu" | "mu_star" | "sigma"> {
  const d = design.nParams;
  const ys = floats(y);

  const { expandedToUnique, eeIdxAfter, eeIdxBefore, eeDelta } = design;
  requireWhole("morris: nParams", d, 1);
  requireIndices("morris: expandedToUnique", expandedToUnique, ys.length);

  for (const ends of [eeIdxAfter, eeIdxBefore]) {
    requireIndices("morris: an effect", ends, expandedToUnique.length);

    if (ends.length !== eeDelta.length || ends.length % d !== 0) throw new Error("morris: the lists of effects differ in length");
  }

  const run = (after: Int32Array, before: Int32Array, delta: Float64Array) => {
    const out = new Float64Array(3 * d);
    check("morris", call("gsa_morris", [ys, expandedToUnique, after, before, delta, BigInt(d)], out));

    return out;
  };

  const out = run(eeIdxAfter, eeIdxBefore, eeDelta);
  const result = { mu: out.slice(0, d), mu_star: out.slice(d, 2 * d), sigma: out.slice(2 * d) };
  const boot = options.bootstrap;

  if (!boot) return result;
  const n = eeDelta.length / d;

  // A resample is a design of the trajectories drawn.
  const all = resample(boot, n, 3 * d, eeDelta.length, (units, count) => {
    const draws = new Float64Array(count * 3 * d);

    for (let i = 0; i < count; i++) {
      const [after, before, delta] = [new Int32Array(n * d), new Int32Array(n * d), new Float64Array(n * d)];

      for (let j = 0; j < n; j++) {
        const from = units[i * n + j] * d;

        for (let k = 0; k < d; k++) {
          after[j * d + k] = eeIdxAfter[from + k];
          before[j * d + k] = eeIdxBefore[from + k];
          delta[j * d + k] = eeDelta[from + k];
        }
      }

      draws.set(run(after, before, delta), i * 3 * d);
    }

    return draws;
  });

  return { ...result, ...intervals(boot, all, ["mu", "mu_star", "sigma"], d) };
}

/** S1, ST and the variance from the `2 D + 1` blocks of a Kucherenko design. */
export function analyzeKucherenko(
  y: Values,
  nParams: number,
  options: { bootstrap?: BootstrapOptions } = {},
): Result<Floats<"S1" | "ST" | "variance">, "S1" | "ST"> {
  const [ys, scale] = limited(floats(y));
  requireWhole("kucherenko: nParams", nParams, 1);

  if (ys.length === 0 || ys.length % (2 * nParams + 1) !== 0) {
    throw new Error(`n_runs ${ys.length} must be divisible by 2*D+1 = ${2 * nParams + 1}`);
  }

  const blocks = 2 * nParams + 1;

  const run = (outputs: Float64Array) => {
    const out = new Float64Array(blocks);
    check("kucherenko", call("gsa_kucherenko", [outputs, BigInt(nParams)], out));

    return out;
  };

  const out = run(ys);
  const result = { S1: out.slice(0, nParams), ST: out.slice(nParams, 2 * nParams), variance: out.slice(2 * nParams).map((v) => v / scale / scale) };
  const boot = options.bootstrap;

  if (!boot) return result;
  const n = ys.length / blocks;

  const all = resample(boot, n, blocks, ys.length, (units, count) => {
    const draws = new Float64Array(count * blocks);
    const own = new Float64Array(ys.length);

    for (let i = 0; i < count; i++) {
      for (let b = 0; b < blocks; b++) for (let j = 0; j < n; j++) own[b * n + j] = ys[b * n + units[i * n + j]];
      draws.set(run(own), i * blocks);
    }

    // An index without an estimate has no interval, also when some draws miss the runs that failed.
    for (let i = 0; i < draws.length; i++) if (Number.isNaN(out[i % blocks])) draws[i] = NaN;

    return draws;
  });

  return { ...result, ...intervals(boot, all, ["S1", "ST"], nParams) };
}

/** What {@link analyzeEfast} reads of the studio's eFAST design. */
export interface EfastDesign {
  nParams: number;
  nPerCurve: number;
  M: number;
}

export function analyzeEfast({ nParams, nPerCurve, M }: EfastDesign, y: Values) {
  const ys = floats(y);
  requireWhole("efast: nParams", nParams, 1);
  requireWhole("efast: M", M, 1);

  if (ys.length !== nPerCurve * nParams) {
    throw new Error(`efast: design has ${nPerCurve * nParams} runs but y has ${ys.length} values`);
  }

  requireWhole("efast: nPerCurve", nPerCurve, Math.max(4 * M * M * (nParams - 1), 2 * M) + 1);
  const omega = Math.floor((nPerCurve - 1) / (2 * M));
  const out = new Float64Array(2 * nParams);
  const sizes = [nPerCurve, omega, M, Math.floor(omega / 2)].map(BigInt);
  // Each curve has its own scale, as in jaxgsa.
  const curves = new Float64Array(ys.length);

  for (let at = 0; at < ys.length; at += nPerCurve) {
    const curve = ys.subarray(at, at + nPerCurve);
    let low = curve[0];
    let high = curve[0];

    for (let i = 1; i < nPerCurve; i++) {
      if (curve[i] < low) low = curve[i];

      if (curve[i] > high) high = curve[i];
    }

    const scale = spreadScale(low, high);

    for (let i = 0; i < nPerCurve; i++) curves[at + i] = curve[i] * scale;
  }

  check("efast", call("gsa_efast", [curves, ...sizes], out));

  const constant = ys.every((v) => v === ys[0]);
  let mean = 0;

  for (const v of ys) mean += v / ys.length;
  let spread = 0;

  for (const v of ys) spread += (v - mean) ** 2 / ys.length;

  if (constant || spread < 2 ** -1022) out.fill(NaN);

  return { S1: out.slice(0, nParams), ST: out.slice(nParams) };
}
