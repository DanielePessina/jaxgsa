/** Compares the Blood kernels with the pinned Python results and with the studio's own functions. */
import { defaultDevice, init } from "@jax-js/jax";
import borgonovoGolden from "@goldens/borgonovo.json";
import pawnGolden from "@goldens/pawn.json";
import pceGolden from "@goldens/pce.json";
import shapleyGolden from "@goldens/shapley.json";
import sobolGolden from "@goldens/sobol.json";
import * as studioBorgonovo from "@/jaxgsa/borgonovo/analyze";
import * as studioPawn from "@/jaxgsa/pawn/analyze";
import * as studioPce from "@/jaxgsa/pce/analyze";
import * as studioShapley from "@/jaxgsa/shapley/analyze";
import * as studioSobol from "@/jaxgsa/sobol/analyze";
import wasm from "../dist/jaxgsa_blood.wasm?url";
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

async function main() {
  throws("a call before initBlood throws", () => blood.analyzeSobol(new Float64Array(8), 2), "initBlood");
  const start = performance.now();
  await blood.initBlood(wasm);
  times.push({ case: "load Blood", "Blood ms": +(performance.now() - start).toFixed(1) });
  const again = performance.now();
  await init("wasm");
  defaultDevice("wasm");
  times.push({ case: "start the studio's engine", "studio ms": +(performance.now() - again).toFixed(1) });

  const pinned = 1e-8;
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

  for (const [n, d, order] of [[512, 6, 3], [2048, 10, 3], [4096, 6, 5]]) {
    const { x, y } = cloud(n, d);
    const p = uniform(d);
    const options = { order, diagnostics: true };
    const terms = (r: { diagnostics?: blood.PceDiagnostics }): Result => ({ ...r, fit: Object.values(r.diagnostics ?? {}) });
    const name = `pce N=${n} D=${d} order=${order}`;
    compare(name, () => terms(blood.analyzePce(p, x, y, options)), () => terms(studioPce.analyzePce(p, x, y, options)), 1e-7);
    const [a, b] = [blood.analyzeShapleyPce(p, x, y, options), studioShapley.analyzeShapleyPce(p, x, y, options)];
    agree(`${name}: Shapley as the studio`, { ...a }, { ...b }, 1e-7);
    check(`${name}: same order`, a.order === b.order, `${a.order}, ${b.order}`);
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
    throws("y of another length", () => blood.analyzePce(p, x, y.slice(1)), "rows");
    throws("a categorical input", () => blood.analyzePce({ names: ["a"], marginals: [{ kind: "categorical", probs: [1] }] }, [0], [0]), "categorical");
  }
  check("the normal distribution", Math.abs(blood.normalCdf(1.959963984540054) - 0.975) < 1e-14 && Math.abs(blood.normalCdf(-6) / 9.865876450376981e-10 - 1) < 1e-12 && Math.abs(blood.normalCdf(-2.9999) / blood.normalCdf(-3.0000001) - 1) < 4e-4);

  for (const method of ["morris", "efast", "kucherenko"]) throws(`${method} has no Blood version`, () => blood.requireBloodMethod(method), "no Blood version");
}

main()
  .then(() => postMessage({ checks, times }))
  .catch((error: unknown) => postMessage({ checks, times, failure: String((error as Error).stack ?? error) }));
