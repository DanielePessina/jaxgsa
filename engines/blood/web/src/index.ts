/**
 * The Blood kernels for a browser, behind the analyze functions of the jaxgsa studio.
 *
 * `initBlood` loads the module once. The analyze functions are then synchronous and take and return
 * what the studio's functions of the same name do, in float64. Only `analyzeKucherenko` differs: it
 * takes plain arrays. Nothing falls back to another engine.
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
  /** The smallest part of a term that the terms before it leave unexplained. jaxgsa warns below 1e-9. */
  pivotShare: number;
  /** How far the total indices move with twice the ridge. jaxgsa warns above 1e-3. */
  ridgeSensitivity: number;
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
let compiled: WebAssembly.Module | null = null;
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

/** Run a kernel on copies of the arrays. `out`, the last argument, is copied back. */
function call(name: `gsa_${string}`, args: (Block | number | bigint)[], out: Float64Array): number {
  if (!kernels || !compiled) throw new Error("blood: call and await initBlood first");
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
    // After a trap the module's memory cannot be trusted, so the next call gets a new one.
    if (error instanceof WebAssembly.RuntimeError) {
      blocks.length = 0;
      kernels = start(new WebAssembly.Instance(compiled, {}));
      throw new Error(`blood: ${name} stopped (${error.message})`);
    }

    throw error;
  } finally {
    for (const [at, a] of blocks) k.blood_free(at, Math.max(a.byteLength, 1));
  }
}

function check(name: string, code: number): void {
  if (code !== 0) throw new Error(`blood: ${name} refused its arguments (code ${code})`);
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
// Sobol
// ---------------------------------------------------------------------------

export interface AnalyzeSobolOptions {
  calcSecondOrder?: boolean;
  baseN?: number;
  /** Maps each row of the Saltelli design to its output in `y`. */
  expandedToUnique?: Int32Array;
}

/** S1 and ST (`saltelli-jansen`) of a design with `(D + 2)` rows per base point. */
export function analyzeSobol(y: Values, nParams: number, options: AnalyzeSobolOptions = {}) {
  if (options.calcSecondOrder) throw new Error("jaxgsa.sobol.analyze: calcSecondOrder=true is not supported yet");
  requireWhole("jaxgsa.sobol.analyze: nParams", nParams, 1);
  const map = options.expandedToUnique;
  const own = floats(y);

  if (map) requireIndices("jaxgsa.sobol.analyze: expandedToUnique", map, own.length);
  const expanded = scaled(map ? gather(own, map) : own);
  const n = expanded.length / (nParams + 2);

  if (!Number.isInteger(n) || n === 0) {
    throw new Error(`jaxgsa.sobol.analyze: n_expanded=${expanded.length} is not a multiple of step=${nParams + 2}`);
  }

  if (options.baseN !== undefined && options.baseN !== n) {
    throw new Error(`jaxgsa.sobol.analyze: baseN=${options.baseN} does not match the derived base_n=${n}`);
  }

  const out = new Float64Array(2 * nParams);
  check("sobol", call("gsa_point", [expanded, BigInt(n), BigInt(nParams), 1n, 0], out));

  return { S1: out.slice(0, nParams), ST: out.slice(nParams) };
}

// ---------------------------------------------------------------------------
// Borgonovo
// ---------------------------------------------------------------------------

export interface BorgonovoOptions {
  gridSize?: number;
  bandwidth?: number | null;
  nClasses?: number | null;
}

/** Row numbers in ascending order of input `k`, NaN last; equal values keep their order. */
function rowOrder(x: Float64Array, d: number, k: number): Int32Array {
  const own = column(x, d, k);

  return rowNumbers(own.length).sort((a, b) => {
    if (own[a] < own[b]) return -1;

    return own[a] > own[b] ? 1 : +Number.isNaN(own[a]) - +Number.isNaN(own[b]);
  });
}

/** Refuse an output of 2 to 20 values that each repeat 5 times or more on average: it has no density. */
function requireContinuous(y: Float64Array): void {
  const seen = new Set<number>();

  for (let i = 0; i < y.length && seen.size <= 20; i++) seen.add(y[i]);

  if (seen.size > 1 && seen.size <= 20 && seen.size * 5 <= y.length) {
    throw new Error(`borgonovo: the output takes only ${seen.size} distinct values, and delta needs a continuous output`);
  }
}

export function analyzeBorgonovo(problem: ProblemSpec, x: Values, y: Values, options: BorgonovoOptions = {}) {
  const [xs, ys, d] = [floats(x), floats(y), problem.names.length];
  const n = countRows("borgonovo", d, xs, ys);

  if (problem.marginals.some(({ kind }) => kind === "categorical")) throw new Error("borgonovo: categorical inputs are not supported");
  const [gridSize, bandwidth] = [options.gridSize ?? 100, options.bandwidth ?? null];
  requireWhole("borgonovo: gridSize", gridSize, 2);

  if (bandwidth !== null && !(bandwidth > 0 && bandwidth < Infinity)) throw new Error(`borgonovo: bandwidth must be above 0, got ${bandwidth}`);
  requireContinuous(ys);
  const m = options.nClasses ?? Math.min(Math.ceil(n ** (2 / (7 + Math.tanh((1500 - n) / 500)))), 48);
  requireWhole("borgonovo: nClasses", m, 2, n);
  const edges = Array.from({ length: m + 1 }, (_, c) => Math.floor((c * n) / m));
  const sizes = edges.slice(1).map((edge, c) => edge - edges[c]);
  const width = Math.max(...sizes);
  const members = new Int32Array(d * m * width);
  const counts = new BigInt64Array(d * m);
  const constant: boolean[] = [];
  // jaxgsa takes a variance below the normal numbers for 0, and the indices of a constant output are 0.
  const still = variance(ys) < 2 ** -1022;

  for (let k = 0; k < d; k++) {
    const order = rowOrder(xs, d, k);
    constant.push(still || xs[order[0] * d + k] === xs[order[n - 1] * d + k]);

    for (let c = 0; c < m; c++) {
      members.set(order.subarray(edges[c], edges[c + 1]), (k * m + c) * width);
      counts[k * m + c] = BigInt(sizes[c]);
    }
  }

  const out = new Float64Array(2 * d + 2);

  const code = call(
    "gsa_borgonovo",
    [
      scaled(ys),
      BigInt(n),
      1n,
      1n,
      BigInt(d),
      rowNumbers(n),
      BigUint64Array.of(BigInt(d), BigInt(d), BigInt(m), BigInt(width)),
      members,
      counts,
      BigInt(gridSize),
      bandwidth ?? NaN,
      0.01,
      NaN,
    ],
    out,
  );

  check("borgonovo", code);
  const pick = (from: number) => out.slice(from, from + d).map((v, k) => (constant[k] ? 0 : v));

  return { delta: pick(0), S1: pick(d) };
}

// ---------------------------------------------------------------------------
// PAWN
// ---------------------------------------------------------------------------

export interface PawnOptions {
  nClasses?: number;
  statistic?: "median" | "max" | "mean";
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

export function analyzePawn(problem: ProblemSpec, x: Values, y: Values, options: PawnOptions = {}) {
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

  const pawn = new Float64Array(d);
  // A NaN or an infinity has no place in the order of the outputs, so every index is NaN.
  if (!ys.every(Number.isFinite)) return { pawn: pawn.fill(NaN) };
  check("pawn", call("gsa_pawn", [ys, own, rowNumbers(n), BigInt(n), BigInt(classes), BigInt(statistic)], pawn));

  return { pawn };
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
function requireIndependent(problem: ProblemSpec, x: Float64Array): void {
  const { names } = problem;
  const n = x.length / names.length;
  const basis: Float64Array[] = [];

  for (const [k, name] of names.entries()) {
    const own = column(x, names.length, k);
    const [low, high] = extremes(own);

    if (low === high) throw new Error(`pce: input "${name}" has the same value in every row`);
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
      throw new Error(`pce: input "${name}" is a linear combination of the inputs before it`);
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
  requireIndependent(problem, xs);
  const width = 3 * d + 5;
  const out = new Float64Array(ys.length * width);
  const args = [inputs, outputs, hermite, multiIndex(d, order), BigInt(order), ridge ?? NaN];
  const code = call("gsa_surrogate", args, out);

  if (code === 2) throw new Error("pce: the inputs do not determine the polynomial terms. Add runs or lower the order.");
  check("pce", code);

  return ys.map((_, q) => {
    const own = out.subarray(q * width, (q + 1) * width);
    const [explainedVariance, cvRmse, stdY, pivotShare, ridgeSensitivity] = own.subarray(3 * d);

    return {
      S1: own.slice(0, d),
      ST: own.slice(d, 2 * d),
      Sh: own.slice(2 * d, 3 * d),
      order,
      diagnostics: { explainedVariance, cvRmse, stdY, pivotShare, ridgeSensitivity },
    };
  });
}

/** Shapley effects of the same fit as {@link analyzePce}, with its S1 and ST. */
export function analyzeShapleyPce(problem: ProblemSpec, x: Values, y: Values, options: PceFitOptions = {}) {
  const [{ diagnostics, ...result }] = analyzePceOutputs(problem, x, [y], options);

  return { ...result, diagnostics: options.diagnostics ? diagnostics : undefined };
}

export function analyzePce(problem: ProblemSpec, x: Values, y: Values, options: PceFitOptions = {}) {
  const { S1, ST, order, diagnostics } = analyzeShapleyPce(problem, x, y, options);

  return { S1, ST, order, diagnostics };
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

export function analyzeMorris(design: MorrisDesign, y: Values) {
  const d = design.nParams;
  const ys = floats(y);

  const { expandedToUnique, eeIdxAfter, eeIdxBefore, eeDelta } = design;
  requireWhole("morris: nParams", d, 1);
  requireIndices("morris: expandedToUnique", expandedToUnique, ys.length);

  for (const ends of [eeIdxAfter, eeIdxBefore]) {
    requireIndices("morris: an effect", ends, expandedToUnique.length);

    if (ends.length !== eeDelta.length || ends.length % d !== 0) throw new Error("morris: the lists of effects differ in length");
  }

  const out = new Float64Array(3 * d);
  check("morris", call("gsa_morris", [ys, expandedToUnique, eeIdxAfter, eeIdxBefore, eeDelta, BigInt(d)], out));

  return { mu: out.slice(0, d), mu_star: out.slice(d, 2 * d), sigma: out.slice(2 * d) };
}

/** S1, ST and the variance from the `2 D + 1` blocks of a Kucherenko design. */
export function analyzeKucherenko(y: Values, nParams: number) {
  const ys = floats(y);
  requireWhole("kucherenko: nParams", nParams, 1);

  if (ys.length === 0 || ys.length % (2 * nParams + 1) !== 0) {
    throw new Error(`n_runs ${ys.length} must be divisible by 2*D+1 = ${2 * nParams + 1}`);
  }

  const out = new Float64Array(2 * nParams + 1);
  check("kucherenko", call("gsa_kucherenko", [ys, BigInt(nParams)], out));

  return { S1: out.slice(0, nParams), ST: out.slice(nParams, 2 * nParams), variance: out.slice(2 * nParams) };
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

  for (let at = 0; at < ys.length; at += nPerCurve) curves.set(scaled(ys.subarray(at, at + nPerCurve)), at);
  check("efast", call("gsa_efast", [curves, ...sizes], out));

  return { S1: out.slice(0, nParams), ST: out.slice(nParams) };
}
