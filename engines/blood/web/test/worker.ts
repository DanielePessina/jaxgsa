/** Compares the Blood kernels with the pinned Python results and with the studio's own functions. */
import { defaultDevice, init, numpy as np } from "@jax-js/jax";
import borgonovoGolden from "@goldens/borgonovo.json";
import efastGolden from "@goldens/efast.json";
import kucherenkoGolden from "@goldens/kucherenko.json";
import morrisGolden from "@goldens/morris.json";
import pawnGolden from "@goldens/pawn.json";
import pceGolden from "@goldens/pce.json";
import shapleyGolden from "@goldens/shapley.json";
import sobolGolden from "@goldens/sobol.json";
import * as studioBorgonovo from "@/jaxgsa/borgonovo/analyze";
import * as studioEfast from "@/jaxgsa/efast/analyze";
import { analyzeKucherenko as studioKucherenko } from "@/jaxgsa/kucherenko";
import * as studioMorris from "@/jaxgsa/morris/analyze";
import { sampleMorris } from "@/jaxgsa/morris/sample";
import * as studioPawn from "@/jaxgsa/pawn/analyze";
import * as studioPce from "@/jaxgsa/pce/analyze";
import * as studioShapley from "@/jaxgsa/shapley/analyze";
import * as studioSobol from "@/jaxgsa/sobol/analyze";
import python from "./expected.json";
import wasm from "../wasm/jaxgsa_blood.wasm?url";
import * as blood from "../src/index";

type Result = Record<string, unknown>;
const checks: { name: string; ok: boolean; detail: string }[] = [];
const times: Record<string, number | string>[] = [];

function check(name: string, ok: boolean, detail = "") {
  checks.push({ name, ok, detail });
}

/** The largest difference over the arrays of `want`. NaN must meet NaN. */
function gap(got: Result, want: Result): number {
  let most = 0;

  for (const [key, values] of Object.entries(want)) {
    if (!Array.isArray(values) && !(values instanceof Float64Array)) continue;
    const own = got[key] as Float64Array;

    if (own.length !== values.length) return Infinity;
    values.forEach((v: number, i: number) => {
      if (Number.isNaN(v) !== Number.isNaN(own[i])) most = Infinity;
      else if (!Number.isNaN(v)) most = Math.max(most, Math.abs(own[i] - v));
    });
  }

  return most;
}

function agree(name: string, got: Result, want: Result, limit: number) {
  const most = gap(got, want);
  check(name, most <= limit, `largest difference ${most.toExponential(1)}`);
}

function throws(name: string, run: () => unknown, words: string) {
  try {
    run();
    check(name, false, "no error");
  } catch (error) {
    check(name, String(error).includes(words), String(error));
  }
}

const uniform = (d: number): blood.ProblemSpec => ({
  names: Array.from({ length: d }, (_, k) => `x${k}`),
  marginals: Array.from({ length: d }, () => ({ kind: "uniform", low: 0, high: 1 }) as const),
});

/** A repeatable stream of numbers in [0, 1). */
function stream(seed: number) {
  let state = seed;

  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;

    return state / 2 ** 32;
  };
}

function cloud(n: number, d: number) {
  const next = stream(n + d);
  const x = Float64Array.from({ length: n * d }, next);

  const y = Float64Array.from({ length: n }, (_, i) => {
    let v = Math.sin(6 * x[i * d]) + x[i * d + 1] ** 2;

    for (let k = 2; k < d; k++) v += (x[i * d + k] * x[i * d + k - 1]) / k;

    return v + 0.05 * next();
  });

  return { x, y };
}

function median(run: () => unknown): number {
  const spent: number[] = [];
  const end = performance.now() + 300;

  while (spent.length < 3 || (performance.now() < end && spent.length < 100)) {
    const start = performance.now();
    run();
    spent.push(performance.now() - start);
  }

  return spent.slice(1).sort((a, b) => a - b)[(spent.length - 1) >> 1];
}

function compare(name: string, ours: () => Result, theirs: () => Result, limit: number, timed = true) {
  agree(`${name}: as the studio`, ours(), theirs(), limit);

  if (timed) {
    const [a, b] = [median(ours), median(theirs)];
    times.push({ case: name, "Blood ms": +a.toFixed(2), "studio ms": +b.toFixed(2), ratio: +(b / a).toFixed(1) });
  }
}

const golden = (g: { x: number[][]; y: number[] }) => ({ x: Float64Array.from(g.x.flat()), y: Float64Array.from(g.y) });
const ishigami = uniform(3);
ishigami.marginals = ishigami.marginals.map(() => ({ kind: "uniform", low: -Math.PI, high: Math.PI }));

/** The interval of each value of `values`, `(resamples, width)`, by a plain sort. */
function plainIntervals(draws: number[][], level: number) {
  const at = (sorted: number[], share: number) => {
    const place = share * (sorted.length - 1);
    const low = Math.floor(place);

    return sorted[low] + (place - low) * (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]);
  };

  const sorted = draws[0].map((_, k) => draws.map((draw) => draw[k]).sort((a, b) => a - b));

  return [(1 - level) / 2, (1 + level) / 2].flatMap((share) => sorted.map((own) => at(own, share)));
}

type Bounded = { conf?: Record<string, blood.Interval>; droppedDraws?: number };

const ends = ({ conf = {} }: Bounded) =>
  (["low", "high"] as const).flatMap((side) => Object.values(conf).flatMap((c) => [...c[side]]));

/** Every resample again, by the estimator itself on the rows, base points or trajectories drawn. */
function bootstrap() {
  const options = { resamples: 150, seed: 2 ** 40 + 3, level: 0.9 };

  const byHand = (n: number, one: (units: number[]) => number[], width: number) => {
    const next = blood.integers(options.seed, n);
    const draws = Array.from({ length: options.resamples }, () => one(Array.from({ length: n }, next)));
    check("a resample has all values", draws.every((draw) => draw.length === width));

    return { all: plainIntervals(draws, options.level) };
  };

  // 136 terms, so the refits need two batches.
  const [n, d] = [300, 15];
  const { x, y } = cloud(n, d);
  const p = uniform(d);
  const table = (units: number[]) => [Float64Array.from(units.flatMap((i) => Array.from(x.subarray(i * d, (i + 1) * d)))), Float64Array.from(units, (i) => y[i])];

  const shapley = blood.analyzeShapleyPce(p, x, y, { bootstrap: options });
  const refit = (units: number[]) => {
    const [u, v] = table(units);
    const { S1, ST, Sh } = blood.analyzeShapleyPce(p, u, v);

    return [...S1, ...ST, ...Sh];
  };
  agree("shapley intervals: as by hand", { all: ends(shapley) }, byHand(n, refit, 3 * d), 1e-6);
  const pce = blood.analyzePce(p, x, y, { bootstrap: options });
  check("pce intervals: those of the same fit", gap({ a: [...pce.conf!.S1.low, ...pce.conf!.ST.high] }, { a: [...shapley.conf!.S1.low, ...shapley.conf!.ST.high] }) === 0);
  const done: number[] = [];
  const counted = blood.analyzePce(p, x, y, { bootstrap: { ...options, onDraws: (count) => done.push(count) } });
  check("onDraws counts the finished resamples", done.length > 1 && done.every((v, i) => v > (done[i - 1] ?? 0)) && done.at(-1) === options.resamples, done.join(" "));
  check("onDraws does not change the draws", gap({ a: ends(counted) }, { a: ends(pce) }) === 0);
  const two = blood.analyzePceOutputs(p, x, [y.map((v) => v * v), y], { bootstrap: options });
  check("pce intervals: two outputs together", gap({ a: ends(two[1]) }, { a: ends(shapley) }) < 1e-9);

  const pawn = blood.analyzePawn(p, x, y, { bootstrap: options });
  const next = blood.integers(options.seed, n);
  const draws = Array.from({ length: options.resamples }, () => {
    const [u, v] = table(Array.from({ length: n }, next));

    return [...blood.analyzePawn(p, u, v).pawn];
  });
  const moved = draws.map((draw) => draw.map((v, k) => v - draws.reduce((sum, own) => sum + own[k], 0) / draws.length + pawn.pawn[k]));
  agree("pawn intervals: as by hand, moved to the estimate", { all: ends(pawn) }, { all: plainIntervals(moved, options.level) }, 1e-12);

  // A resample alone gets a grid of its own range, so these agree only roughly.
  const few = cloud(1500, 3);
  const small = uniform(3);
  const densities = blood.analyzeBorgonovo(small, few.x, few.y, { bootstrap: options });
  const again = (units: number[]) => {
    const u = Float64Array.from(units.flatMap((i) => Array.from(few.x.subarray(i * 3, i * 3 + 3))));
    const own = blood.analyzeBorgonovo(small, u, Float64Array.from(units, (i) => few.y[i]));

    return [...own.delta, ...own.S1];
  };
  agree("borgonovo intervals: as by hand", { all: ends(densities) }, byHand(1500, again, 6), 2e-3);

  // Tied inputs keep the order in which the resample drew them, as in Python.
  const steps = cloud(300, 2);
  const coarse = steps.x.map((v) => Math.floor(4 * v) / 3);
  const tied = blood.analyzeBorgonovo(uniform(2), coarse, steps.y, { bootstrap: options });
  const drawn = (units: number[]) => {
    const u = Float64Array.from(units.flatMap((i) => [coarse[2 * i], coarse[2 * i + 1]]));
    const own = blood.analyzeBorgonovo(uniform(2), u, Float64Array.from(units, (i) => steps.y[i]));

    return [...own.delta, ...own.S1];
  };
  agree("borgonovo intervals, tied inputs: as by hand", { all: ends(tied) }, byHand(300, drawn, 4), 2e-3);

  // Inputs on a third of their range: each resample needs a ridge of its own.
  const part = cloud(300, 3);
  const third = part.x.map((v) => 0.3 * v);
  const hard = blood.analyzePce(uniform(3), third, part.y, { order: 5, bootstrap: options });
  const own = (units: number[]) => {
    const u = Float64Array.from(units.flatMap((i) => Array.from(third.subarray(3 * i, 3 * i + 3))));
    const { S1, ST } = blood.analyzePce(uniform(3), u, Float64Array.from(units, (i) => part.y[i]), { order: 5 });

    return [...S1, ...ST];
  };
  agree("pce intervals, inputs on a third of their range: as by hand", { all: ends(hard) }, byHand(300, own, 6), 1e-5);
  check("a sound pce bootstrap has no weak draws", pce.weakDraws === 0 && hard.weakDraws === 0, `${pce.weakDraws}, ${hard.weakDraws}`);
  const flatter = blood.analyzePce(uniform(3), part.x.map((v) => 0.02 * v), part.y, { order: 4, bootstrap: options });
  check("a nearly singular pce bootstrap has weak draws", flatter.weakDraws === options.resamples, String(flatter.weakDraws));

  const spoiled = blood.analyzePce(uniform(3), part.x, part.y.map((v, i) => (i === 9 ? NaN : v)), { bootstrap: options });
  check("pce: a draw without the run that failed counts", spoiled.S1.every(Number.isNaN) && ends(spoiled).every(Number.isFinite) && spoiled.droppedDraws! > 6 * 75 && spoiled.droppedDraws! < 6 * 115, String(spoiled.droppedDraws));
  // 20 terms on 24 rows: many resamples have fewer rows than terms.
  const scarce = blood.analyzePce(uniform(3), part.x.slice(0, 72), part.y.slice(0, 24), { fitRatio: 1, bootstrap: options });
  const scarcely = (units: number[]) => {
    const u = Float64Array.from(units.flatMap((i) => Array.from(part.x.subarray(3 * i, 3 * i + 3))));
    const { S1, ST } = blood.analyzePce(uniform(3), u, Float64Array.from(units, (i) => part.y[i]), { fitRatio: 1 });

    return [...S1, ...ST];
  };
  agree("pce intervals, fewer rows than terms: as by hand", { all: ends(scarce) }, byHand(24, scarcely, 6), 1e-3);

  const many: number[] = [];
  const columns = Array.from({ length: 200 }, (_, q) => part.y.map((v) => v + q * v * v));
  blood.analyzePceOutputs(uniform(3), part.x, columns, { bootstrap: { resamples: 1500, seed: 1, onDraws: (count) => many.push(count) } });
  check("many outputs make the batches smaller", many[0] * 200 * 20 <= 2 ** 21 && many.at(-1) === 1500, many.join(" "));

  // The bootstrap centres on the whole design, and an analysis of its own on the resample.
  const base = 512;
  const design = Float64Array.from({ length: base * 5 }, stream(4));
  const f = (row: number) => {
    const [i, j] = [Math.floor(row / 5), row % 5];
    const at = (k: number) => design[(j === 4 || j === k + 1 ? 1 : 0) * base * 2 + i + (k % 2) * base];

    return at(0) + 2 * at(1) + at(2) * at(1);
  };
  const outputs = Float64Array.from({ length: base * 5 }, (_, row) => f(row));
  const sobol = blood.analyzeSobol(outputs, 3, { bootstrap: options });
  const groups = (units: number[]) => {
    const own = blood.analyzeSobol(Float64Array.from(units.flatMap((i) => Array.from(outputs.subarray(i * 5, i * 5 + 5)))), 3);

    return [...own.S1, ...own.ST];
  };
  agree("sobol intervals: as by hand", { all: ends(sobol) }, byHand(base, groups, 6), 1e-2);

  const blocks = Float64Array.from({ length: 7 * 200 }, (_, i) => Math.sin(i % 200) + 0.3 * Math.sin(i * i));
  const kucherenko = blood.analyzeKucherenko(blocks, 3, { bootstrap: options });
  const points = (units: number[]) => {
    const own = blood.analyzeKucherenko(Float64Array.from({ length: 1400 }, (_, i) => blocks[i - (i % 200) + units[i % 200]]), 3);

    return [...own.S1, ...own.ST];
  };
  agree("kucherenko intervals: as by hand", { all: ends(kucherenko) }, byHand(200, points, 6), 1e-12);

  const paths = sampleMorris(uniform(3), 30, { verbose: false });
  const runs = Float64Array.from({ length: paths.samples.length / 3 }, stream(8));
  const morris = blood.analyzeMorris(paths, runs, { bootstrap: options });
  const effect = (t: number, k: number) => (runs[paths.expandedToUnique[paths.eeIdxAfter[3 * t + k]]] - runs[paths.expandedToUnique[paths.eeIdxBefore[3 * t + k]]]) / paths.eeDelta[3 * t + k];
  const measures = (units: number[]) => {
    const own = [0, 1, 2].map((k) => units.map((t) => effect(t, k)));
    const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

    return [...own.map(mean), ...own.map((v) => mean(v.map(Math.abs))), ...own.map((v) => Math.sqrt((mean(v.map((e) => (e - mean(v)) ** 2)) * 30) / 29))];
  };
  agree("morris intervals: as by hand", { all: ends(morris) }, byHand(30, measures, 9), 1e-12);

  check("the estimates are the same with intervals", [
    [shapley, blood.analyzeShapleyPce(p, x, y)],
    [pawn, blood.analyzePawn(p, x, y)],
    [densities, blood.analyzeBorgonovo(small, few.x, few.y)],
    [sobol, blood.analyzeSobol(outputs, 3)],
    [kucherenko, blood.analyzeKucherenko(blocks, 3)],
    [morris, blood.analyzeMorris(paths, runs)],
  ].every(([a, b]) => gap(a as Result, b as Result) === 0));
  check("the seed decides the intervals", gap({ a: ends(blood.analyzePawn(p, x, y, { bootstrap: options })) }, { a: ends(pawn) }) === 0 && gap({ a: ends(blood.analyzePawn(p, x, y, { bootstrap: { ...options, seed: 1 } })) }, { a: ends(pawn) }) > 0);

  const still = blood.analyzePce(p, x, y.map(() => 0.1), { bootstrap: options });
  check("no usable draw gives NaN and drops nothing", ends(still).every(Number.isNaN) && still.droppedDraws === 0);
  // Of 3 rows with outputs 0, 0, 1, a resample is constant with a chance of 1 in 3.
  const rare = blood.analyzeKucherenko([0, 0, 1, 0, 1, 1, 1, 0, 1], 1, { bootstrap: options });
  check("draws that are NaN are counted and left out", rare.droppedDraws! > 60 && rare.droppedDraws! < 140 && ends(rare).every(Number.isFinite), String(rare.droppedDraws));
  const failed = outputs.map((v, i) => (i === 9 ? NaN : v));
  const lost = blood.analyzeKucherenko(blocks.map((v, i) => (i === 9 ? NaN : v)), 3, { bootstrap: options });
  const absent = blood.analyzePawn(p, x, y.map((v, i) => (i === 9 ? NaN : v)), { bootstrap: options });
  const gone = blood.analyzeBorgonovo(small, few.x, few.y.map((v, i) => (i === 9 ? NaN : v)), { bootstrap: options });
  for (const [name, own] of Object.entries({ kucherenko: lost, pawn: absent, borgonovo: gone, sobol: blood.analyzeSobol(failed, 3, { bootstrap: options }) })) {
    check(`${name}: an estimate of NaN has no interval`, ends(own).every(Number.isNaN) && own.droppedDraws === 0);
  }
  throws("half a resample", () => blood.analyzePawn(p, x, y, { bootstrap: { resamples: 0.5, seed: 1 } }), "resamples");
  throws("a negative seed", () => blood.analyzePawn(p, x, y, { bootstrap: { resamples: 5, seed: -1 } }), "seed");
  throws("a level in percent", () => blood.analyzePawn(p, x, y, { bootstrap: { resamples: 5, seed: 1, level: 95 } }), "level");
}

/** Inputs that once gave wrong numbers without an error. The studio shares some of these faults, so the numbers are Python's. */
function onceWrong() {
  const { x, y } = cloud(400, 3);
  const p = uniform(3);
  const fit = (name: string, x: Float64Array, y: Float64Array, order: number, want: Result & { cvRmse: number }, limit: number) => {
    const { diagnostics, ...found } = blood.analyzePce(p, x, y, { order, diagnostics: true });
    agree(`${name}: pinned Python`, { ...found, cv: [diagnostics!.cvRmse / want.cvRmse] }, { ...want, cv: [1] }, limit);

    return diagnostics!;
  };
  fit("pce, inputs on a third of their range", x.map((v) => 0.3 * v), y, 6, python.narrow, 1e-7);
  const narrow = fit("pce, inputs on a twentieth of their range", x.map((v) => 0.05 * v), y, 4, python.narrower, 1e-5);
  check("a nearly singular fit says so", narrow.pivotShare < 1e-9 && narrow.ridgeSensitivity > 1e-3, JSON.stringify(narrow));
  const levels = fit("pce, inputs with four levels", x.map((v) => Math.round(3 * v) / 3), y, 6, python.levels, 1e-4);
  check("a singular fit says so", levels.pivotShare < 1e-20, JSON.stringify(levels));
  fit("pce, an output with a large mean", x, y.map((v) => v + 1e6), 3, python.offset, 1e-6);
  const half = { fitRatio: 1, diagnostics: true };
  const full = blood.analyzePce(p, x.slice(0, 60), y.slice(0, 20), half);
  check("a fit through every point has a leave-one-out error", Math.abs(full.diagnostics!.cvRmse / python.interpolated.cvRmse - 1) < 1e-5, String(full.diagnostics!.cvRmse));
  const wide = cloud(1782, 2);
  agree("borgonovo, class edges at 1,782 rows: pinned Python", blood.analyzeBorgonovo(uniform(2), wide.x, wide.y), python.edges, 1e-10);

  const huge = y.map((v) => v * 1e200);
  agree("borgonovo, outputs near 1e200", blood.analyzeBorgonovo(p, x, huge), blood.analyzeBorgonovo(p, x, y), 1e-10);
  agree("sobol, outputs near 1e200", blood.analyzeSobol(huge, 3), blood.analyzeSobol(y, 3), 1e-10);
  const design = { nParams: 1, nPerCurve: 400, M: 4 };
  agree("efast, outputs near 1e200", blood.analyzeEfast(design, huge), blood.analyzeEfast(design, y), 1e-10);

  // The squares of these outputs overflow, but the measures with their unit fit.
  const options = { bootstrap: { resamples: 50, seed: 1 } };
  const unit = 2 ** 660;
  const vast = y.map((v) => v * unit);
  const down = (values: Float64Array) => values.map((v) => v / unit);
  const [surface, tall] = [y, vast].map((v) => blood.analyzePce(p, x, v, { ...options, diagnostics: true }));
  agree("pce, outputs near 1e199", { S1: tall.S1, ST: tall.ST, all: ends(tall) }, { S1: surface.S1, ST: surface.ST, all: ends(surface) }, 1e-10);
  agree(
    "pce diagnostics, outputs near 1e199",
    { all: [tall.diagnostics!.cvRmse / unit, tall.diagnostics!.stdY / unit, tall.diagnostics!.explainedVariance] },
    { all: [surface.diagnostics!.cvRmse, surface.diagnostics!.stdY, surface.diagnostics!.explainedVariance] },
    1e-10,
  );
  const [runs, high] = [y, vast].map((v) => blood.analyzeKucherenko(v.subarray(0, 399), 3, options));
  agree("kucherenko, outputs near 1e199", { S1: high.S1, ST: high.ST, all: ends(high) }, { S1: runs.S1, ST: runs.ST, all: ends(runs) }, 1e-10);
  check("a variance that does not fit is infinite", high.variance[0] === Infinity);
  const paths = sampleMorris(p, 20, { verbose: false });
  const count = paths.samples.length / 3;
  const [low, top] = [y, vast].map((v) => blood.analyzeMorris(paths, v.subarray(0, count), options));
  agree(
    "morris, outputs near 1e199",
    { mu: down(top.mu), star: down(top.mu_star), sigma: down(top.sigma), all: ends(top).map((v) => v / unit) },
    { mu: low.mu, star: low.mu_star, sigma: low.sigma, all: ends(low) },
    1e-10,
  );

  const faint = y.map((v) => v * 1e-160);
  check("a variance that vanishes is 0, as in Python", blood.analyzeBorgonovo(p, x, faint).delta.every((v) => v === 0) && blood.analyzeEfast(design, faint).S1.every(Number.isNaN));

  for (const bad of [NaN, Infinity]) {
    const failed = y.map((v, i) => (i === 5 ? bad : v));
    check(`pawn, an output of ${bad}`, blood.analyzePawn(p, x, failed).pawn.every(Number.isNaN));
  }

  const column = (k: number, value: (i: number) => number) => x.map((v, i) => (i % 3 === k ? value(i) : v));
  throws("pce, a constant input", () => blood.analyzePce(p, column(1, () => 0.5), y), "same value");
  throws("pce, two equal inputs", () => blood.analyzePce(p, column(2, (i) => x[i - 2]), y), "linear combination");
  throws("pce, a sum of inputs", () => blood.analyzePce(p, column(2, (i) => 0.3 * x[i - 2] + 0.7 * x[i - 1]), y), "linear combination");
  throws("pce, too few rows", () => blood.analyzePce(p, x.slice(0, 21), y.slice(0, 7)), "cannot fit");
  throws("pce, a negative ridge", () => blood.analyzePce(p, x, y, { ridge: -1 }), "ridge");
  throws("pce, no fitRatio", () => blood.analyzePce(p, x, y, { fitRatio: NaN }), "fitRatio");
  throws("borgonovo, a categorical input", () => blood.analyzeBorgonovo({ names: ["a"], marginals: [{ kind: "categorical", probs: [1] }] }, y, y), "categorical inputs are not supported");
  throws("borgonovo, three output values", () => blood.analyzeBorgonovo(p, x, y.map((_, i) => i % 3)), "only 3 distinct values");
  throws("borgonovo, a grid below 2", () => blood.analyzeBorgonovo(p, x, y, { gridSize: -1 }), "gridSize");
  throws("borgonovo, no bandwidth", () => blood.analyzeBorgonovo(p, x, y, { bandwidth: 0 }), "bandwidth");
  throws("borgonovo, one class", () => blood.analyzeBorgonovo(p, x, y, { nClasses: 1 }), "nClasses");
  throws("borgonovo, more classes than rows", () => blood.analyzeBorgonovo(p, x, y, { nClasses: 401 }), "nClasses");
  throws("pawn, an unknown statistic", () => blood.analyzePawn(p, x, y, { statistic: "sum" as "max" }), "statistic");
  throws("sobol, a map outside y", () => blood.analyzeSobol(y, 3, { expandedToUnique: Int32Array.of(0, 1, 2, 3, 400) }), "outside 0 to 399");
}

async function main() {
  throws("a call before initBlood throws", () => blood.analyzeSobol(new Float64Array(8), 2), "initBlood");
  const names = Object.getOwnPropertyNames(globalThis).length;
  await blood.initBlood("missing.wasm").then(() => check("a missing file is an error", false), () => check("a missing file is an error", true));
  const start = performance.now();
  await blood.initBlood(wasm);
  times.push({ case: "load Blood", "Blood ms": +(performance.now() - start).toFixed(1) });
  check("Blood adds nothing global", Object.getOwnPropertyNames(globalThis).length === names);
  const again = performance.now();
  await init("wasm");
  defaultDevice("wasm");
  times.push({ case: "start the studio's engine", "studio ms": +(performance.now() - again).toFixed(1) });

  const pinned = 1e-8;
  {
    // The page has a switch between the engines, so they take turns in one worker.
    const y = Float64Array.from(sobolGolden.y);

    for (const turn of [1, 2, 3]) {
      agree(`turn ${turn}: the studio's engine`, { ...studioSobol.analyzeSobol(y, 3) }, sobolGolden.expected, pinned);
      await blood.initBlood(wasm);
      agree(`turn ${turn}: Blood`, blood.analyzeSobol(y, 3), sobolGolden.expected, pinned);
    }
  }
  {
    const { x, y } = golden(borgonovoGolden);
    agree("borgonovo: pinned Python", blood.analyzeBorgonovo(ishigami, x, y), borgonovoGolden.expected, pinned);
  }
  {
    const { x, y } = golden(pawnGolden);
    agree("pawn: pinned Python", blood.analyzePawn(ishigami, x, y), pawnGolden.expected, pinned);
  }
  {
    const { x, y } = golden(pceGolden);
    const { order, ridge } = pceGolden.config;
    agree("pce: pinned Python", blood.analyzePce(ishigami, x, y, { order, ridge }), pceGolden.expected, pinned);
  }
  {
    const { x, y } = golden(shapleyGolden);
    const { order } = shapleyGolden.config;
    agree("shapley: pinned Python", blood.analyzeShapleyPce(ishigami, x, y, { order }), shapleyGolden.expected, pinned);
  }
  agree("sobol: pinned Python", blood.analyzeSobol(sobolGolden.y, 3), sobolGolden.expected, pinned);

  agree("kucherenko: pinned Python", blood.analyzeKucherenko(kucherenkoGolden.y, 3), { S1: kucherenkoGolden.expected.S1, ST: kucherenkoGolden.expected.ST, variance: [kucherenkoGolden.expected.variance].flat() }, pinned);
  {
    const { n_per_curve: nPerCurve, M } = efastGolden.config;
    agree("efast: pinned Python", blood.analyzeEfast({ nParams: 3, nPerCurve, M }, efastGolden.y), efastGolden.expected, pinned);
    const g = morrisGolden.design;
    const design = {
      nParams: 3,
      nTrajectories: g.n_trajectories,
      expandedToUnique: Int32Array.from(g.expanded_to_unique),
      eeIdxAfter: Int32Array.from(g.ee_idx_after.flat()),
      eeIdxBefore: Int32Array.from(g.ee_idx_before.flat()),
      eeDelta: Float64Array.from(g.ee_delta.flat()),
    };
    agree("morris: pinned Python", blood.analyzeMorris(design, morrisGolden.y), morrisGolden.expected, pinned);
    throws("morris with too few outputs", () => blood.analyzeMorris(design, morrisGolden.y.slice(1)), "outside 0 to");
  }

  for (const r of [16, 1024]) {
    const design = sampleMorris(uniform(6), r, { verbose: false });
    const y = Float64Array.from({ length: design.samples.length / 6 }, stream(r));
    compare(`morris r=${r} D=6`, () => blood.analyzeMorris(design, y), () => ({ ...studioMorris.analyzeMorris(design, y) }), 1e-12);
  }

  for (const n of [256, 8192]) {
    const y = Float64Array.from({ length: 13 * n }, stream(n)).map((v) => v + 1000);
    const theirs = () => studioKucherenko(np.zeros([13 * n, 6], { dtype: np.float64 }), np.array(y, { dtype: np.float64 }));
    compare(`kucherenko N=${n} D=6`, () => blood.analyzeKucherenko(y, 6), theirs, 1e-10);
  }

  for (const nPerCurve of [1025, 1024, 8192]) {
    const next = stream(nPerCurve);
    const y = Float64Array.from({ length: 6 * nPerCurve }, (_, i) => 5 + Math.sin(i / 9) + next());
    const design = { nParams: 6, nPerCurve, M: 4, samples: new Float64Array(0) };
    const name = `efast N=${nPerCurve} D=6`;
    const want = await studioEfast.analyzeEfast(design, y);
    agree(`${name}: as the studio`, blood.analyzeEfast(design, y), { ...want }, 1e-10);
    const start = performance.now();

    for (let i = 0; i < 5; i++) await studioEfast.analyzeEfast(design, y);
    const theirs = (performance.now() - start) / 5;
    const ours = median(() => blood.analyzeEfast(design, y));
    times.push({ case: name, "Blood ms": +ours.toFixed(2), "studio ms": +theirs.toFixed(2), ratio: +(theirs / ours).toFixed(1) });
    check(`${name}: a constant curve has no indices`, Number.isNaN(blood.analyzeEfast(design, y.fill(0.1, 0, nPerCurve)).ST[0]));
  }

  for (const [n, d] of [[1024, 6], [16384, 6]]) {
    const next = stream(n);
    const design = Float64Array.from({ length: n * (d + 2) }, next);
    const map = Int32Array.from(design, (_, i) => (i * 7) % design.length);
    const options = { expandedToUnique: map };
    const run = (f: typeof blood.analyzeSobol) => () => f(design, d, options) as unknown as Result;
    compare(`sobol N=${n} D=${d}`, run(blood.analyzeSobol), run(studioSobol.analyzeSobol as typeof blood.analyzeSobol), 1e-10);
  }

  for (const [n, d] of [[1024, 6], [8192, 6]]) {
    const { x, y } = cloud(n, d);
    const p = uniform(d);
    compare(`borgonovo N=${n} D=${d}`, () => blood.analyzeBorgonovo(p, x, y), () => ({ ...studioBorgonovo.analyzeBorgonovo(p, x, y) }), 1e-10);
    compare(`pawn N=${n} D=${d}`, () => blood.analyzePawn(p, x, y), () => ({ ...studioPawn.analyzePawn(p, x, y) }), 1e-12);
  }

  for (const [n, d, order] of [[512, 6, 3], [2048, 10, 3], [1024, 6, 4]]) {
    const { x, y } = cloud(n, d);
    const p = uniform(d);
    const options = { order, diagnostics: true };
    const terms = (r: { diagnostics?: blood.PceDiagnostics }): Result => ({ ...r, fit: [r.diagnostics?.explainedVariance, r.diagnostics?.cvRmse, r.diagnostics?.stdY] });
    const name = `pce N=${n} D=${d} order=${order}`;
    compare(name, () => terms(blood.analyzePce(p, x, y, options)), () => terms(studioPce.analyzePce(p, x, y, options)), 1e-7);
    const [a, b] = [blood.analyzeShapleyPce(p, x, y, options), studioShapley.analyzeShapleyPce(p, x, y, options)];
    agree(`${name}: Shapley as the studio`, { ...a }, { ...b }, 1e-7);
    check(`${name}: same order`, a.order === b.order, `${a.order}, ${b.order}`);
  }
  {
    const { x } = cloud(2048, 10);
    const p = uniform(10);
    const ys = Array.from({ length: 50 }, (_, q) => cloud(2048, 10 + (q % 3)).y.map((v) => (q === 7 ? 0.1 : v * (q + 1))));
    const start = performance.now();
    const together = blood.analyzePceOutputs(p, x, ys);
    const middle = performance.now();
    const alone = ys.map((y) => blood.analyzeShapleyPce(p, x, y, { diagnostics: true }));
    times.push({ case: "pce, 50 outputs of N=2048 D=10: together, then one by one", "Blood ms": +(middle - start).toFixed(0), ratio: +((performance.now() - middle) / (middle - start)).toFixed(1) });
    const flat = (r: blood.PceResult | (typeof alone)[0]): Result => ({ all: [...r.S1, ...r.ST, ...r.Sh, ...Object.values(r.diagnostics ?? {})] });
    check("50 outputs together are as 50 alone", together.every((r, q) => gap(flat(r), flat(alone[q])) < 1e-9 * (q + 1)));
    throws("an output of another length", () => blood.analyzePceOutputs(p, x, [ys[0], ys[1].slice(1)]), "output 1 of ys");
  }
  {
    // 1,771 terms. The studio's engine needs longer than a test should take.
    const { x, y } = cloud(4096, 20);
    const start = performance.now();
    const { S1, order } = blood.analyzePce(uniform(20), x, y, { order: 3, diagnostics: true });
    times.push({ case: "pce N=4096 D=20 order=3", "Blood ms": +(performance.now() - start).toFixed(0) });
    check("a large pce fit is finite", order === 3 && S1.every(Number.isFinite));
  }
  {
    const { x, y } = cloud(600, 3);
    const p = uniform(3);
    p.marginals[1] = { kind: "gaussian", mean: 0.5, variance: 0.1 };
    p.marginals[2] = { kind: "gaussian", mean: 0.4, variance: 0.2, low: 0, high: 1 };
    // The studio's normal distribution has errors of 1e-7, so a value at a class edge can move.
    compare("pawn, gaussian inputs", () => blood.analyzePawn(p, x, y), () => ({ ...studioPawn.analyzePawn(p, x, y) }), 1e-12, false);
    throws("pce refuses a truncated gaussian", () => blood.analyzePce(p, x, y), "truncated");
    p.marginals[2] = { kind: "gaussian", mean: 0.4, variance: 0.2 };
    compare("pce, gaussian inputs", () => ({ ...blood.analyzePce(p, x, y) }), () => ({ ...studioPce.analyzePce(p, x, y) }), 1e-7, false);

    for (const statistic of ["max", "mean"] as const) {
      const options = { statistic, nClasses: 7 };
      const rounded = y.map((v) => Math.round(4 * v));
      compare(`pawn ${statistic}, tied outputs`, () => blood.analyzePawn(p, x, rounded, options), () => ({ ...studioPawn.analyzePawn(p, x, rounded, options) }), 1e-12, false);
    }

    const flat = y.map(() => 0.1);
    check("a constant output has no pce indices", blood.analyzePce(p, x, flat).S1.every(Number.isNaN));
    check("a constant output has no Sobol indices", blood.analyzeSobol(flat.slice(0, 50), 3).S1.every(Number.isNaN));
    check("a constant output has delta 0", blood.analyzeBorgonovo(p, x, flat).delta.every((v) => v === 0));
    const still = x.map((v, i) => (i % 3 === 1 ? 0.5 : v));
    check("a constant input has delta 0", blood.analyzeBorgonovo(p, still, y).delta[1] === 0);
    check("a small sample lowers the order", blood.analyzePce(p, x.slice(0, 60), y.slice(0, 20), { order: 6 }).order === 2);
    throws("y of another length", () => blood.analyzePce(p, x, y.slice(1)), "599 values");
    throws("a categorical input", () => blood.analyzePce({ names: ["a"], marginals: [{ kind: "categorical", probs: [1] }] }, [0], [0]), "categorical");
  }
  bootstrap();
  onceWrong();
  check("the normal distribution", Math.abs(blood.normalCdf(1.959963984540054) - 0.975) < 1e-14 && Math.abs(blood.normalCdf(-6) / 9.865876450376981e-10 - 1) < 1e-12 && Math.abs(blood.normalCdf(-2.9999) / blood.normalCdf(-3.0000001) - 1) < 4e-4);
}

main()
  .then(() => postMessage({ checks, times }))
  .catch((error: unknown) => postMessage({ checks, times, failure: String((error as Error).stack ?? error) }));
