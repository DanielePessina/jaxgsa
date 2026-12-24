/**
 * The Blood kernels for a browser, behind the analyze functions of the jaxgsa studio.
 *
 * `initBlood` loads the module once. The analyze functions are then synchronous and take and return
 * what the studio's functions of the same name do, in float64. Only `analyzeKucherenko` differs: it
 * takes plain arrays. Nothing falls back to another engine.
 *
 * All but `analyzeEfast` take the option `bootstrap` and then also return intervals. The indices
 * themselves are the same with and without it.
 */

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
}

type Values = Float64Array | number[];
type Block = Float64Array | Int32Array | BigInt64Array | BigUint64Array;

interface Exports {
  memory: WebAssembly.Memory;
  blood_alloc(bytes: number, align: number): number;
  blood_free(at: number, bytes: number): void;
  __wasm_call_ctors?(): void;
  [kernel: `gsa_${string}`]: (...args: (number | bigint)[]) => number;
}

let started: Promise<void> | null = null;
let kernels: Exports | null = null;

/** Load the module once. `source` is its URL, or its bytes. */
export function initBlood(source: string | URL | BufferSource): Promise<void> {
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

    if (!answer.ok) throw new Error(`blood: ${String(source)} answered ${answer.status}`);
    bytes = await answer.arrayBuffer();
  } else {
    bytes = source;
  }

  const { instance } = await WebAssembly.instantiate(bytes, {});
  // SAFETY: web/build.py builds the module with these exports.
  const loaded = instance.exports as unknown as Exports;
  loaded.__wasm_call_ctors?.();
  kernels = loaded;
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

/** Run a kernel on copies of the arrays. `out`, the last argument, is copied back. */
function call(name: `gsa_${string}`, args: (Block | number | bigint)[], out: Float64Array): number {
  if (!kernels) throw new Error("blood: call and await initBlood first");
  const k = kernels;
  const blocks: [number, Block][] = [];

  try {
    const flat = [...args, out].flatMap((a) => {
      if (typeof a !== "object") return [a];
      const at = k.blood_alloc(Math.max(a.byteLength, 1), 16) >>> 0;

      if (at === 0) throw new Error(`blood: ${name} is out of memory`);
      blocks.push([at, a]);

      return [at, a.length];
    });

    // The memory can move while it grows, so the views are made after the last allocation.
    for (const [at, a] of blocks) {
      new Uint8Array(k.memory.buffer, at, a.byteLength).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    }

    const code = k[name](...flat);
    out.set(new Float64Array(k.memory.buffer, blocks[blocks.length - 1][0], out.length));

    return code;
  } catch (error) {
    // After a trap the module's memory cannot be trusted. The next call must load it again.
    if (error instanceof WebAssembly.RuntimeError) {
      kernels = null;
      started = null;
      blocks.length = 0;
      throw new Error(`blood: ${name} stopped, probably out of memory (${error.message})`);
    }

    throw error;
  } finally {
    for (const [at, a] of blocks) k.blood_free(at, Math.max(a.byteLength, 1));
  }
}

function check(name: string, code: number): void {
  if (code !== 0) throw new Error(`blood: ${name} refused its arguments (code ${code})`);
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

/**
 * Draw `n` of `n` units with replacement, `resamples` times, and return `width` values of each resample.
 *
 * `draw` gets `count` resamples as unit numbers, `(count, n)`, and returns their values, `(count, width)`.
 * `size` is how many numbers one resample needs in its largest array. It sets `count`, so the memory
 * does not grow with the number of resamples.
 */
function resample(
  { resamples, seed, level = 0.95, onDraws }: BootstrapOptions,
  n: number,
  width: number,
  size: number,
  draw: (units: Int32Array, count: number) => Float64Array,
): Float64Array {
  if (!Number.isInteger(resamples) || resamples < 1) throw new Error(`bootstrap: resamples must be a whole number >= 1, got ${resamples}`);

  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error(`bootstrap: seed must be a whole number >= 0, got ${seed}`);

  if (!(level > 0 && level < 1)) throw new Error(`bootstrap: level must be between 0 and 1, got ${level}`);
  const next = integers(seed, n);
  const out = new Float64Array(resamples * width);
  const most = Math.max(1, Math.floor(BATCH / Math.max(size, n)));

  for (let from = 0; from < resamples; from += most) {
    const count = Math.min(most, resamples - from);
    const units = new Int32Array(count * n);

    for (let i = 0; i < units.length; i++) units[i] = next();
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

/** S1 and ST (`saltelli-jansen`) of a design with `(D + 2)` rows per base point. */
export function analyzeSobol(y: Values, nParams: number, options: AnalyzeSobolOptions = {}): Result<Floats<"S1" | "ST">, "S1" | "ST"> {
  if (options.calcSecondOrder) throw new Error("jaxgsa.sobol.analyze: calcSecondOrder=true is not supported yet");
  const map = options.expandedToUnique;
  const own = floats(y);
  const expanded = map ? gather(own, map) : own;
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

/** Row numbers in ascending order of input `k`; equal values keep their order. */
function rowOrder(x: Float64Array, d: number, k: number): Int32Array {
  const own = column(x, d, k);

  return rowNumbers(own.length).sort((a, b) => own[a] - own[b]);
}

export function analyzeBorgonovo(problem: ProblemSpec, x: Values, y: Values, options: BorgonovoOptions = {}): Result<Floats<"delta" | "S1">, "delta" | "S1"> {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("borgonovo", d, xs, ys);
  const m = options.nClasses ?? Math.min(Math.ceil(n ** (2 / (7 + Math.tanh((1500 - n) / 500)))), 48);
  const edges = Array.from({ length: m + 1 }, (_, c) => Math.floor((c / m) * n));
  const sizes = edges.slice(1).map((edge, c) => edge - edges[c]);
  const width = Math.max(...sizes);
  const members = new Int32Array(d * m * width);
  const counts = new BigInt64Array(d * m);
  const constant: boolean[] = [];
  const orders: Int32Array[] = [];

  for (let k = 0; k < d; k++) {
    const order = rowOrder(xs, d, k);
    orders.push(order);
    constant.push(xs[order[0] * d + k] === xs[order[n - 1] * d + k]);

    for (let c = 0; c < m; c++) {
      members.set(order.subarray(edges[c], edges[c + 1]), (k * m + c) * width);
      counts[k * m + c] = BigInt(sizes[c]);
    }
  }

  const step = 2 * d + 2;

  /** Delta and S1 of `count` samples, then whether the sample is constant and one unused number. */
  const run = (rows: Int32Array, classes: Int32Array, sizes: BigInt64Array, count: number) => {
    const out = new Float64Array(count * step);
    const layout = BigUint64Array.of(BigInt(d), BigInt(d), BigInt(m), BigInt(width));
    const settings = [BigInt(options.gridSize ?? 100), options.bandwidth ?? NaN, 0.01, NaN];
    const shape = [n, 1, count, d].map(BigInt);
    check("borgonovo", call("gsa_borgonovo", [ys, ...shape, rows, layout, classes, sizes, ...settings], out));

    for (let i = 0; i < count; i++) {
      for (let k = 0; k < d; k++) if (constant[k]) out[i * step + k] = out[i * step + d + k] = 0;
    }

    return out;
  };

  const out = run(rowNumbers(n), members, counts, 1);
  const result = { delta: out.slice(0, d), S1: out.slice(d, 2 * d) };
  const boot = options.bootstrap;

  if (!boot) return result;

  const all = resample(boot, n, step, members.length, (units, count) => {
    const times = tally(units, n);
    const classes = new Int32Array(count * members.length);
    const sizes = new BigInt64Array(count * counts.length);

    for (let i = 0; i < count; i++) {
      sizes.set(counts, i * counts.length);

      // The rows drawn in the order of each input, cut into classes of the same sizes as before.
      for (let k = 0; k < d; k++) {
        const start = (i * d + k) * m * width;
        let [c, held] = [0, 0];

        for (const row of orders[k]) {
          for (let left = times[i * n + row]; left > 0; left--) {
            while (held === edges[c + 1] - edges[c]) [c, held] = [c + 1, 0];
            classes[start + c * width + held++] = row;
          }
        }
      }
    }

    const draws = run(units, classes, sizes, count);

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

/** The standard normal distribution function, to rounding: a series near 0, a continued fraction outside. */
export function normalCdf(z: number): number {
  const a = Math.abs(z);

  if (!(a < Infinity)) return Number.isNaN(z) ? NaN : z > 0 ? 1 : 0;
  const density = Math.exp(-0.5 * a * a) / Math.sqrt(2 * Math.PI);
  let upper: number;

  if (a < 3) {
    let [term, sum] = [a, a];

    for (let k = 3; term > 1e-17 * sum; k += 2) {
      term *= (a * a) / k;
      sum += term;
    }

    upper = 0.5 - density * sum;
  } else {
    let tail = a;

    for (let k = 100; k > 0; k--) tail = a + k / tail;
    upper = density / tail;
  }

  return z > 0 ? 1 - upper : upper;
}

/** The class of each value of an input: equal shares of its distribution, or `classes` when outside it. */
function classesOf(spec: MarginalSpec, values: Float64Array, classes: number): Int32Array {
  let share: (v: number) => number;

  if (spec.kind === "categorical") throw new Error("pawn: categorical marginals are not yet ported");

  if (spec.kind === "uniform") {
    const scale = 1 / (spec.high - spec.low);
    share = (v) => (v - spec.low) * scale;
  } else {
    const std = Math.sqrt(spec.variance);
    const low = normalCdf(((spec.low ?? -Infinity) - spec.mean) / std);
    const range = normalCdf(((spec.high ?? Infinity) - spec.mean) / std) - low;
    share = (v) => (normalCdf((v - spec.mean) / std) - low) / range;
  }

  const out = new Int32Array(values.length);

  for (let i = 0; i < out.length; i++) {
    const u = share(values[i]);
    out[i] = u >= 0 && u <= 1 ? Math.min(Math.floor(u * classes), classes - 1) : classes;
  }

  return out;
}

export function analyzePawn(problem: ProblemSpec, x: Values, y: Values, options: PawnOptions = {}): Result<Floats<"pawn">, "pawn"> {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("pawn", d, xs, ys);
  const classes = options.nClasses ?? 10;

  if (!(classes >= 2)) throw new Error(`pawn: n_classes must be >= 2, got ${classes}`);
  const own = new Int32Array(d * n);

  for (let k = 0; k < d; k++) {
    own.set(classesOf(problem.marginals[k], column(xs, d, k), classes), k * n);
  }

  const rows = rowNumbers(n);
  const statistic = BigInt(["median", "max", "mean"].indexOf(options.statistic ?? "median"));
  const pawn = new Float64Array(d);
  check("pawn", call("gsa_pawn", [ys, own, rows, BigInt(n), BigInt(classes), statistic], pawn));

  const boot = options.bootstrap;

  if (!boot) return { pawn };

  const all = resample(boot, n, d, n, (units, count) => {
    const draws = new Float64Array(count * d);
    check("pawn", call("gsa_pawn", [ys, own, units, BigInt(n), BigInt(classes), statistic], draws));

    return draws;
  });

  // Resampling raises the index, so the draws of each input move until their mean is the estimate.
  for (let k = 0; k < d; k++) {
    const used = column(all, d, k).filter((v) => !Number.isNaN(v));
    const shift = used.reduce((sum, v) => sum + v, 0) / used.length - pawn[k];

    for (let i = k; i < all.length; i += d) all[i] -= shift;
  }

  return { pawn, ...intervals(boot, all, ["pawn"], d) };
}

// ---------------------------------------------------------------------------
// Polynomial chaos and Shapley effects
// ---------------------------------------------------------------------------

export interface PceFitOptions {
  order?: number;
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

  for (const [q, y] of ys.entries()) {
    if (y.length !== n) throw new Error(`pce: x has ${n} rows but output ${q} of ys has ${y.length} values`);
    outputs.set(y, q * n);
  }

  const most = Math.max(1, Math.floor((options.fitRatio ?? 0.5) * n));
  let order = options.order ?? 3;

  if (!Number.isInteger(order) || order < 1) throw new Error(`pce: order must be a whole number >= 1, got ${order}`);

  while (order > 1 && termCount(d, order) > most) order -= 1;
  const { out: inputs, hermite } = reference(problem, xs);
  const width = 3 * d + 3;
  const out = new Float64Array(ys.length * width);
  const index = multiIndex(d, order);
  const args = [inputs, outputs, hermite, index, BigInt(order), options.ridge ?? 1e-8];
  const code = call("gsa_surrogate", args, out);

  if (code === 2) throw new Error("pce: the inputs do not determine the polynomial terms. Add runs or lower the order.");
  check("pce", code);
  const boot = options.bootstrap;
  const step = 3 * d;

  // Every output sees the same resamples, so they share the costly part of each refit.
  const all =
    boot &&
    resample(boot, n, ys.length * step, (index.length / d) ** 2, (units, count) => {
      const draws = new Float64Array(count * ys.length * step);
      check("pce", call("gsa_surrogate_draws", [...args, tally(units, n)], draws));

      return draws;
    });

  return ys.map((_, q) => {
    const own = out.subarray(q * width, (q + 1) * width);
    const [explainedVariance, cvRmse, stdY] = own.subarray(3 * d);

    return {
      S1: own.slice(0, d),
      ST: own.slice(d, 2 * d),
      Sh: own.slice(2 * d, 3 * d),
      order,
      diagnostics: { explainedVariance, cvRmse, stdY },
      ...(boot && all && intervals(boot, all, ["S1", "ST", "Sh"], d, q * step)),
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
): Result<Pick<PceResult, "S1" | "ST" | "order"> & { diagnostics?: PceDiagnostics }, "S1" | "ST"> {
  const { S1, ST, order, diagnostics, conf, droppedDraws: dropped = 0 } = analyzeShapleyPce(problem, x, y, options);

  if (!conf) return { S1, ST, order, diagnostics };
  // A failed refit drops the draws of all three indices, and this function returns two.
  const droppedDraws = (dropped * 2) / 3;

  return { S1, ST, order, diagnostics, conf: { S1: conf.S1, ST: conf.ST }, droppedDraws };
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

  if (design.expandedToUnique.some((at) => at >= ys.length)) {
    throw new Error(`morris: the design has more runs than y has values (${ys.length})`);
  }

  const { expandedToUnique, eeIdxAfter, eeIdxBefore, eeDelta } = design;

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
  const ys = floats(y);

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
  const result = { S1: out.slice(0, nParams), ST: out.slice(nParams, 2 * nParams), variance: out.slice(2 * nParams) };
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

  if (ys.length !== nPerCurve * nParams) {
    throw new Error(`efast: design has ${nPerCurve * nParams} runs but y has ${ys.length} values`);
  }

  const omega = Math.floor((nPerCurve - 1) / (2 * M));
  const out = new Float64Array(2 * nParams);
  const sizes = [nPerCurve, omega, M, Math.floor(omega / 2)].map(BigInt);
  check("efast", call("gsa_efast", [ys, ...sizes], out));

  return { S1: out.slice(0, nParams), ST: out.slice(nParams) };
}
