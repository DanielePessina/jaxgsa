/**
 * Checks the Rust module for the studio with Node, without a browser: its exports, and the analyze
 * functions of `../src/index.ts` against the pinned Python results and against its own earlier
 * results in `pinned.json`. `web/src/site/sharedProblems.spec.ts` has more Python results.
 *
 * Usage: `node engines/rust/web/test/check.mjs`. Node 24 or newer reads the TypeScript files itself.
 * After a change that must give other results, add `--pin` to write `pinned.json` again.
 */
import { readFileSync, writeFileSync } from "node:fs";
import * as rust from "../src/index.ts";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const json = (path) => JSON.parse(read(path));
const golden = (name) => json(`../../../../goldens/v1.1.0/${name}.json`);
const wasm = read("../wasm/jaxgsa_rust.wasm");
const python = json("expected.json");

const failures = [];
const times = [];
let passed = 0;

function check(name, ok, detail = "") {
  if (ok) passed += 1;
  else failures.push(`${name}: ${detail}`);
}

/** The largest difference over the arrays of `want`. NaN must meet NaN, and an infinity its equal. */
function gap(got, want) {
  let most = 0;
  let found = 0;

  for (const [key, values] of Object.entries(want)) {
    if (!Array.isArray(values) && !(values instanceof Float64Array)) continue;
    const own = got[key];

    if (own?.length !== values.length) return Infinity;
    found += values.length;
    values.forEach((v, i) => {
      if (Object.is(own[i], v)) return;
      const apart = Math.abs(own[i] - v);
      most = Number.isNaN(apart) ? Infinity : Math.max(most, apart);
    });
  }

  return found > 0 ? most : Infinity;
}

function agree(name, got, want, limit) {
  const most = gap(got, want);
  check(name, most <= limit, `largest difference ${most.toExponential(1)}, limit ${limit}`);
}

function throws(name, run, words) {
  try {
    run();
    check(name, false, "no error");
  } catch (error) {
    check(name, String(error).includes(words), String(error));
  }
}

const allNaN = (values) => values.every(Number.isNaN);
const allFinite = (values) => values.every(Number.isFinite);

const uniform = (d, low = 0, high = 1) => ({
  names: Array.from({ length: d }, (_, k) => `x${k}`),
  marginals: Array.from({ length: d }, () => ({ kind: "uniform", low, high })),
});

/** A repeatable stream of numbers in [0, 1). */
function stream(seed) {
  let state = seed;

  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;

    return state / 2 ** 32;
  };
}

function cloud(n, d) {
  const next = stream(n + d);
  const x = Float64Array.from({ length: n * d }, next);

  const y = Float64Array.from({ length: n }, (_, i) => {
    let v = Math.sin(6 * x[i * d]) + x[i * d + 1] ** 2;

    for (let k = 2; k < d; k++) v += (x[i * d + k] * x[i * d + k - 1]) / k;

    return v + 0.05 * next();
  });

  return { x, y };
}

/** Paths of `d` steps, each along one input, and the design that jaxgsa would give for them. */
function trajectories(r, d) {
  const next = stream(r * d);
  const [after, before, delta] = [[], [], []];

  for (let t = 0; t < r; t++) {
    const order = Array.from({ length: d }, (_, k) => [next(), k]).sort((a, b) => a[0] - b[0]);

    order.forEach(([, k], step) => {
      after[t * d + k] = t * (d + 1) + step + 1;
      before[t * d + k] = t * (d + 1) + step;
      delta[t * d + k] = next() < 0.5 ? -2 / 3 : 2 / 3;
    });
  }

  return {
    nParams: d,
    nTrajectories: r,
    // Two rows of the expanded design can share a run.
    expandedToUnique: Int32Array.from({ length: r * (d + 1) }, (_, i) => i >> 1),
    eeIdxAfter: Int32Array.from(after),
    eeIdxBefore: Int32Array.from(before),
    eeDelta: Float64Array.from(delta),
    runs: (r * (d + 1) + 1) >> 1,
  };
}

const table = ({ x, y }) => ({ x: Float64Array.from(x.flat()), y: Float64Array.from(y) });
const ends = ({ conf }) => Object.values(conf).flatMap(({ low, high }) => [...low, ...high]);
const lasting = { resamples: 150, seed: 2 ** 40 + 3, level: 0.9 };

function theModule() {
  const module = new WebAssembly.Module(wasm);
  const imports = WebAssembly.Module.imports(module);
  check("the module imports nothing", imports.length === 0, JSON.stringify(imports));
  const { exports } = new WebAssembly.Instance(module, {});
  const kernels = ["point", "draws", "borgonovo", "pawn", "morris", "kucherenko", "efast", "ot", "ot1d", "rank", "hsic", "surrogate", "surrogate_draws", "hdmr", "hdmr_basis", "hdmr_fit", "vkoga_cv", "vkoga_fit"];
  const wanted = ["memory", "jaxgsa_alloc", "jaxgsa_free", ...kernels.map((name) => `gsa_${name}`)];

  for (const name of wanted) check(`the module exports ${name}`, name in exports, "missing");
  const sizes = [1, 8, 24, 100000];
  const places = sizes.map((bytes) => exports.jaxgsa_alloc(bytes, 16));
  check("memory starts at a multiple of 16", places.every((at) => at > 0 && at % 16 === 0), places.join(" "));
  places.forEach((at, i) => exports.jaxgsa_free(at, sizes[i]));
  // -1 is 4 GiB here, which a module can never have.
  check("too much memory gives 0", exports.jaxgsa_alloc(-1, 16) === 0 && exports.jaxgsa_alloc(8, 32) === 0);
  const before = exports.memory.buffer.byteLength;

  for (let i = 0; i < 2000; i++) exports.jaxgsa_free(exports.jaxgsa_alloc(100000, 16), 100000);
  check("freed memory is used again", exports.memory.buffer.byteLength === before);
  check("a wrong size gives code 1", exports.gsa_kucherenko(16, 0, 2n, 16, 0) === 1);

  return { imported: imports.length, exported: Object.keys(exports) };
}

function pinned() {
  const limit = 1e-8;
  const ishigami = uniform(3, -Math.PI, Math.PI);
  const [sobol, borgonovo, pawn, pce, shapley] = ["sobol", "borgonovo", "pawn", "pce", "shapley"].map(golden);
  const [kucherenko, efast, morris] = ["kucherenko", "efast", "morris"].map(golden);
  const on = (g, run) => {
    const { x, y } = table(g);

    return run(x, y);
  };
  agree("sobol: pinned Python", rust.analyzeSobol(sobol.y, 3), sobol.expected, limit);
  agree("borgonovo: pinned Python", on(borgonovo, (x, y) => rust.analyzeBorgonovo(ishigami, x, y)), borgonovo.expected, limit);
  agree("pawn: pinned Python", on(pawn, (x, y) => rust.analyzePawn(ishigami, x, y)), pawn.expected, limit);
  const { order, ridge } = pce.config;
  agree("pce: pinned Python", on(pce, (x, y) => rust.analyzePce(ishigami, x, y, { order, ridge })), pce.expected, limit);
  const own = { order: shapley.config.order };
  agree("shapley: pinned Python", on(shapley, (x, y) => rust.analyzeShapleyPce(ishigami, x, y, own)), shapley.expected, limit);
  const { S1, ST, variance } = kucherenko.expected;
  agree("kucherenko: pinned Python", rust.analyzeKucherenko(kucherenko.y, 3), { S1, ST, variance: [variance].flat() }, limit);
  const { n_per_curve: nPerCurve, M } = efast.config;
  agree("efast: pinned Python", rust.analyzeEfast({ nParams: 3, nPerCurve, M }, efast.y), efast.expected, limit);
  const g = morris.design;
  const design = {
    nParams: 3,
    nTrajectories: g.n_trajectories,
    expandedToUnique: Int32Array.from(g.expanded_to_unique),
    eeIdxAfter: Int32Array.from(g.ee_idx_after.flat()),
    eeIdxBefore: Int32Array.from(g.ee_idx_before.flat()),
    eeDelta: Float64Array.from(g.ee_delta.flat()),
  };
  agree("morris: pinned Python", rust.analyzeMorris(design, morris.y), morris.expected, limit);
  throws("morris with too few outputs", () => rust.analyzeMorris(design, morris.y.slice(1)), "outside 0 to");
}

/** Fits that are hard to get right: the terms are nearly dependent, or the fit meets a point exactly. */
function hardFits() {
  const { x, y } = cloud(400, 3);
  const p = uniform(3);
  const fit = (name, x, y, order, want, limit) => {
    const { diagnostics, ...found } = rust.analyzePce(p, x, y, { order, diagnostics: true });
    const cv = [diagnostics.cvRmse / want.cvRmse];
    agree(`${name}: pinned Python`, { ...found, cv }, { ...want, cv: [1] }, limit);

    return diagnostics;
  };
  fit("pce, inputs on a third of their range", x.map((v) => 0.3 * v), y, 6, python.narrow, 1e-7);
  const narrow = fit("pce, inputs on a twentieth of their range", x.map((v) => 0.05 * v), y, 4, python.narrower, 1e-5);
  check("a nearly singular fit says so", narrow.pivotShare < 1e-9 && narrow.ridgeSensitivity > 1e-3, JSON.stringify(narrow));
  const levels = fit("pce, inputs with four levels", x.map((v) => Math.round(3 * v) / 3), y, 6, python.levels, 1e-4);
  check("a singular fit says so", levels.pivotShare < 1e-20, JSON.stringify(levels));
  fit("pce, an output with a large mean", x, y.map((v) => v + 1e6), 3, python.offset, 1e-6);
  const full = rust.analyzePce(p, x.slice(0, 60), y.slice(0, 20), { fitRatio: 1, diagnostics: true });
  const { cvRmse } = full.diagnostics;
  check("a fit through every point has a leave-one-out error", Math.abs(cvRmse / python.interpolated.cvRmse - 1) < 1e-5, String(cvRmse));
  const wide = cloud(1782, 2);
  agree("borgonovo, class edges at 1,782 rows: pinned Python", rust.analyzeBorgonovo(uniform(2), wide.x, wide.y), python.edges, 1e-10);
}

function behaviour() {
  const { x, y } = cloud(400, 3);
  const p = uniform(3);
  const paths = trajectories(30, 3);
  const runs = Float64Array.from({ length: paths.runs }, stream(8));
  const blocks = Float64Array.from({ length: 7 * 200 }, (_, i) => Math.sin(i % 200) + 0.3 * Math.sin(i * i));
  const methods = {
    sobol: (y, options) => rust.analyzeSobol(y, 3, options),
    borgonovo: (y, options) => rust.analyzeBorgonovo(p, x, y, options),
    pawn: (y, options) => rust.analyzePawn(p, x, y, options),
    "optimal transport": (y, options) => rust.analyzeOptimalTransport(p, x, y, options),
    rank: (y, options) => rust.analyzeRank(p, x, y, options),
    pce: (y, options) => rust.analyzePce(p, x, y, options),
    shapley: (y, options) => rust.analyzeShapleyPce(p, x, y, options),
    hdmr: (y, options) => rust.analyzeHdmrOutputs(p, x, [y], options)[0],
    // A search on 100 rows takes a tenth of the time.
    vkoga: (y, options) => rust.analyzeVkoga(p, x.slice(0, 300), y.slice(0, 100), options),
    morris: (_, options) => rust.analyzeMorris(paths, runs, options),
    kucherenko: (_, options) => rust.analyzeKucherenko(blocks, 3, options),
  };

  for (const [name, run] of Object.entries(methods)) {
    const [plain, first, again] = [run(y), run(y, { bootstrap: lasting }), run(y, { bootstrap: lasting })];
    const other = run(y, { bootstrap: { ...lasting, seed: 1 } });
    agree(`${name}: the estimate is the same with intervals`, first, plain, 1e-14);
    agree(`${name}: the same seed gives the same intervals`, { all: ends(again) }, { all: ends(first) }, 1e-14);
    check(`${name}: another seed gives others`, gap({ all: ends(other) }, { all: ends(first) }) > 1e-9);
    check(`${name}: the intervals are finite`, ends(first).length > 0 && allFinite(ends(first)));
  }

  const failed = y.map((v, i) => (i === 9 ? NaN : v));

  for (const name of ["sobol", "borgonovo", "pawn", "optimal transport"]) {
    const { droppedDraws, ...own } = methods[name](failed, { bootstrap: lasting });
    check(`${name}: an estimate of NaN has no interval`, allNaN(ends(own)) && droppedDraws === 0, String(droppedDraws));
  }
  const spoiled = methods.pce(failed, { bootstrap: lasting });
  const { droppedDraws: dropped } = spoiled;
  check("pce: a draw without the run that failed counts", allNaN(spoiled.S1) && allFinite(ends(spoiled)) && dropped > 6 * 75 && dropped < 6 * 115, String(dropped));
  const sound = methods.pce(y, { bootstrap: lasting });
  check("a sound pce bootstrap has no weak draws", sound.weakDraws === 0, String(sound.weakDraws));
  const flatter = rust.analyzePce(p, x.map((v) => 0.02 * v), y, { order: 4, bootstrap: lasting });
  check("a nearly singular pce bootstrap has weak draws", flatter.weakDraws === lasting.resamples, String(flatter.weakDraws));
  const done = [];
  methods.pce(y, { bootstrap: { ...lasting, onDraws: (count) => done.push(count) } });
  check("onDraws counts the finished resamples", done.at(-1) === lasting.resamples, done.join(" "));

  const still = y.map(() => 0.1);
  check("a constant output has no pce indices", allNaN(methods.pce(still).S1));
  check("a constant output has no rank indices", allNaN(methods.rank(still).S1));
  check("a constant output has no hdmr indices", allNaN(methods.hdmr(still).ST));
  check("a constant output has no vkoga indices", allNaN(methods.vkoga(still).S1));
  throws("vkoga, nine rows", () => rust.analyzeVkoga(p, x.slice(0, 27), y.slice(0, 9)), "at least 10 rows");
  throws("vkoga, one input", () => rust.analyzeVkoga(uniform(1), x.slice(0, 400), y), "at least 2 inputs");
  throws("hdmr, 25 rows", () => rust.analyzeHdmrOutputs(p, x.slice(0, 75), [y.slice(0, 25)]), "at least 26 rows");
  throws("hdmr, fewer rows than terms", () => rust.analyzeHdmrOutputs(p, x.slice(0, 180), [y.slice(0, 60)]), "at least 75 rows");
  const own = rust.analyzeHsic(p, x, y);
  check("hsic: the same seed gives the same p-values", gap(rust.analyzeHsic(p, x, y), own) === 0);
  check("hsic: the seed changes the p-values only", gap(rust.analyzeHsic(p, x, y, { seed: 1 }), { R2: own.R2, T: own.T }) === 0);
  check("a constant output has no hsic indices", Object.values(rust.analyzeHsic(p, x, still)).every(allNaN));
  agree("hsic, outputs near 1e199", rust.analyzeHsic(p, x, y.map((v) => v * 2 ** 660)), own, 1e-10);
  throws("hsic, three rows", () => rust.analyzeHsic(p, x.slice(0, 9), y.slice(0, 3)), "at least 4 rows");
  throws("rank, two rows", () => rust.analyzeRank(p, x.slice(0, 6), y.slice(0, 2)), "at least 3 rows");
  check("a constant output has no Sobol indices", allNaN(methods.sobol(still).S1));
  check("a constant output has delta 0", methods.borgonovo(still).delta.every((v) => v === 0));
  const none = methods.pce(still, { bootstrap: lasting });
  check("no usable draw gives NaN and drops nothing", allNaN(ends(none)) && none.droppedDraws === 0);
  const huge = y.map((v) => v * 2 ** 660);

  for (const name of ["sobol", "borgonovo", "optimal transport", "rank", "pce", "hdmr", "vkoga"]) agree(`${name}, outputs near 1e199`, methods[name](huge), methods[name](y), 1e-10);

  const column = (k, value) => x.map((v, i) => (i % 3 === k ? value(i) : v));
  const pce = (x, options) => () => rust.analyzePce(p, x, y, options);
  throws("pce, a constant input", pce(column(1, () => 0.5)), "same value");
  throws("pce, two equal inputs", pce(column(2, (i) => x[i - 2])), "linear combination");
  throws("hdmr, two equal inputs", () => rust.analyzeHdmrOutputs(p, column(2, (i) => x[i - 2]), [y]), "linear combination");
  throws("pce, a negative ridge", pce(x, { ridge: -1 }), "ridge");
  throws("pce, y of another length", () => rust.analyzePce(p, x, y.slice(1)), "399 values");
  throws("borgonovo, a grid below 2", () => methods.borgonovo(y, { gridSize: -1 }), "gridSize");
  throws("pawn, an unknown statistic", () => methods.pawn(y, { statistic: "sum" }), "statistic");
  const together = (ys, options) => rust.analyzeJointTransport(p, x, ys, options);
  const joint = together([y, y.map((v) => v * v)], { bootstrap: { resamples: 20, seed: 1 } });
  check("joint transport solves every class", joint.unsolved === 0 && joint.solves === 21 * p.names.length * 25, `${joint.unsolved} of ${joint.solves}`);
  check("joint transport stops early", together([y], { maxIter: 2 }).unsolved > 0);
  agree("joint transport, constant outputs", together([still, still.map(() => 3)]), { ot: p.names.map(() => 0) }, 0);
  throws("optimal transport, one class", () => methods["optimal transport"](y, { nClasses: 1 }), "nClasses");
  throws("half a resample", () => methods.pawn(y, { bootstrap: { resamples: 0.5, seed: 1 } }), "resamples");
  throws("a level in percent", () => methods.pawn(y, { bootstrap: { ...lasting, level: 95 } }), "level");
  throws("sobol, a map outside y", () => methods.sobol(y, { expandedToUnique: Int32Array.of(0, 1, 2, 3, 400) }), "outside 0 to 399");
  check("the normal distribution", Math.abs(rust.normalCdf(1.959963984540054) - 0.975) < 1e-14);

  const usual = rust.analyzeSobol(y, 3);
  // More memory than a module can have stops the call. The next call gets a new instance.
  throws("a grid that needs too much memory", () => methods.borgonovo(y, { gridSize: 2 ** 30 }), "rust: gsa_borgonovo stopped");
  agree("a call after one that stopped", rust.analyzeSobol(y, 3), usual, 1e-10);

  // 816 terms.
  const large = cloud(4096, 15);
  const start = performance.now();
  const { S1, order } = rust.analyzePce(uniform(15), large.x, large.y, { order: 3, diagnostics: true });
  times.push({ case: "pce N=4096 D=15 order=3", "Rust ms": +(performance.now() - start).toFixed(0) });
  check("a large pce fit is finite", order === 3 && allFinite(S1));
}

// ---------------------------------------------------------------------------
// The comparison with earlier results, for options and sizes that the Python results leave out.
// An independent implementation of the kernels gave the same results within the same limits.
// ---------------------------------------------------------------------------

const writePins = process.argv.includes("--pin");
const pins = writePins ? {} : json("pinned.json");

/** The values, interval ends and fit quality of a result, as arrays. */
function flat({ conf = {}, diagnostics, droppedDraws, weakDraws, order, ...values }) {
  const all = Object.values(conf).flatMap(({ low, high }) => [...low, ...high]);
  const counts = [droppedDraws, weakDraws, order].filter((v) => v !== undefined);
  const own = { ...values };

  if (all.length) own.intervals = all;

  if (counts.length) own.counts = counts;

  if (diagnostics) {
    const { explainedVariance, cvRmse, stdY, pivotShare, ridgeSensitivity } = diagnostics;
    // VKOGA has only two of these.
    // A share can be as small as 1e-30, so its size counts and not its digits.
    own.quality = [explainedVariance, cvRmse, stdY, ridgeSensitivity, Math.log10(pivotShare + 1e-18) / 1e3].map(Number);
  }

  return own;
}

function median(run) {
  const spent = [];
  const end = performance.now() + 150;

  while (spent.length < 4 || (performance.now() < end && spent.length < 100)) {
    const start = performance.now();
    run();
    spent.push(performance.now() - start);
  }

  return spent.slice(1).sort((a, b) => a - b)[(spent.length - 1) >> 1];
}

/** Compares an analysis with its earlier result. JSON has no NaN, so the file has null there. */
function compare(name, run, limit, timed = false) {
  const got = flat(run());

  if (writePins) {
    pins[name] = Object.fromEntries(Object.entries(got).map(([key, values]) => [key, [...values]]));
  } else {
    const want = Object.entries(pins[name] ?? {}).map(([key, values]) => [key, values.map((v) => v ?? NaN)]);
    agree(`${name}: as before`, got, Object.fromEntries(want), limit);
  }

  if (timed) times.push({ case: name, "Rust ms": +median(run).toFixed(2) });
}

function asBefore() {
  for (const [r, d] of [[16, 6], [1024, 6]]) {
    const design = trajectories(r, d);
    const y = Float64Array.from({ length: design.runs }, stream(r));
    compare(`morris r=${r} D=${d}`, () => rust.analyzeMorris(design, y), 1e-11, true);
    compare(`morris r=${r} D=${d}, intervals`, () => rust.analyzeMorris(design, y, { bootstrap: lasting }), 1e-11);
  }

  for (const n of [256, 8192]) {
    const y = Float64Array.from({ length: 13 * n }, stream(n)).map((v) => v + 1000);
    compare(`kucherenko N=${n} D=6`, () => rust.analyzeKucherenko(y, 6), 1e-10, true);
    compare(`kucherenko N=${n} D=6, intervals`, () => rust.analyzeKucherenko(y, 6, { bootstrap: lasting }), 1e-9);
  }

  for (const nPerCurve of [1025, 8192]) {
    const next = stream(nPerCurve);
    const y = Float64Array.from({ length: 6 * nPerCurve }, (_, i) => 5 + Math.sin(i / 9) + next());
    y.fill(0.1, 0, nPerCurve);
    const design = { nParams: 6, nPerCurve, M: 4 };
    compare(`efast N=${nPerCurve} D=6`, () => rust.analyzeEfast(design, y), 1e-10, true);
    check("a constant curve has no eFAST indices", Number.isNaN(rust.analyzeEfast(design, y).ST[0]));
  }

  for (const n of [1024, 16384]) {
    const design = Float64Array.from({ length: n * 8 }, stream(n));
    const expandedToUnique = Int32Array.from(design, (_, i) => (i * 7) % design.length);
    compare(`sobol N=${n} D=6`, () => rust.analyzeSobol(design, 6, { expandedToUnique }), 1e-10, true);
    const options = { expandedToUnique, bootstrap: lasting };
    compare(`sobol N=${n} D=6, intervals`, () => rust.analyzeSobol(design, 6, options), 1e-9, n < 2000);
  }

  for (const n of [1024, 8192]) {
    const { x, y } = cloud(n, 6);
    const p = uniform(6);
    compare(`borgonovo N=${n} D=6`, () => rust.analyzeBorgonovo(p, x, y), 1e-9, true);
    compare(`pawn N=${n} D=6`, () => rust.analyzePawn(p, x, y), 1e-11, true);
    compare(`optimal transport N=${n} D=6`, () => rust.analyzeOptimalTransport(p, x, y), 1e-11, true);
    // Its time grows with the square of the rows.
    if (n < 2000) compare(`hsic N=${n} D=6`, () => rust.analyzeHsic(p, x, y), 1e-11, true);
    compare(`rank N=${n} D=6`, () => rust.analyzeRank(p, x, y), 1e-11, true);
    if (n > 2000) continue;
    compare(`joint transport N=${n} D=6`, () => {
      const { ot, diffusive } = rust.analyzeJointTransport(p, x, [y, y.map((v) => v * v)]);

      return { ot, diffusive };
    }, 1e-7, true);
    compare(`borgonovo N=${n} D=6, intervals`, () => rust.analyzeBorgonovo(p, x, y, { bootstrap: lasting }), 1e-9, true);
    compare(`pawn N=${n} D=6, intervals`, () => rust.analyzePawn(p, x, y, { bootstrap: lasting }), 1e-11, true);
    compare(`rank N=${n} D=6, intervals`, () => rust.analyzeRank(p, x, y, { bootstrap: lasting }), 1e-11, true);
    compare(`optimal transport N=${n} D=6, intervals`, () => rust.analyzeOptimalTransport(p, x, y, { bootstrap: lasting }), 1e-11, true);
  }

  for (const [n, d, order] of [[512, 6, 3], [2048, 10, 3], [1024, 6, 4]]) {
    const { x, y } = cloud(n, d);
    const options = { order, diagnostics: true };
    compare(`shapley N=${n} D=${d} order=${order}`, () => rust.analyzeShapleyPce(uniform(d), x, y, options), 1e-7, true);
  }

  // 136 terms, so the refits need two batches, and two outputs that share a fit.
  const { x, y } = cloud(300, 15);
  const ys = [y.map((v) => v * v), y];
  const options = { diagnostics: true, bootstrap: lasting };
  const both = () => {
    const [a, b] = rust.analyzePceOutputs(uniform(15), x, ys, options).map(flat);

    return { a: Object.values(a).flatMap((v) => [...v]), b: Object.values(b).flatMap((v) => [...v]) };
  };
  compare("pce, two outputs, intervals", both, 1e-6, true);

  // Each resample needs a ridge of its own.
  const part = cloud(300, 3);
  const third = part.x.map((v) => 0.3 * v);
  const refits = { order: 5, bootstrap: lasting };
  compare("pce, inputs on a third of their range, intervals", () => rust.analyzePce(uniform(3), third, part.y, refits), 1e-5, true);
  // 20 terms on 24 rows: many resamples have fewer rows than terms.
  const scarce = { fitRatio: 1, bootstrap: lasting };
  compare("pce, fewer rows than terms, intervals", () => rust.analyzePce(uniform(3), part.x.slice(0, 72), part.y.slice(0, 24), scarce), 1e-3);
  const given = { ridge: 1e-3, diagnostics: true, bootstrap: lasting };
  compare("pce, a given ridge, intervals", () => rust.analyzePce(uniform(3), part.x, part.y, given), 1e-7);

  const surfaces = () => {
    const [a, b] = rust.analyzeHdmrOutputs(uniform(3), part.x, [part.y.map((v) => v * v), part.y], { bootstrap: lasting });

    return { a: [...a.S1, ...a.ST, a.diagnostics.rmse, ...ends(a)], b: [...b.S1, ...b.ST, b.diagnostics.rmse, ...ends(b)] };
  };
  compare("hdmr, two outputs, intervals", surfaces, 1e-7, true);

  // The best fit has coefficients that are large against the outputs.
  compare("vkoga, intervals", () => rust.analyzeVkoga(uniform(3), part.x.slice(0, 450), part.y.slice(0, 150), { bootstrap: lasting }), 1e-4);

  const mixed = uniform(3);
  mixed.marginals[1] = { kind: "gaussian", mean: 0.5, variance: 0.1 };
  mixed.marginals[2] = { kind: "gaussian", mean: 0.4, variance: 0.2 };
  compare("pce, gaussian inputs", () => rust.analyzePce(mixed, part.x, part.y, { diagnostics: true }), 1e-7);
  const rounded = part.y.map((v) => Math.round(4 * v));

  for (const statistic of ["max", "mean", "median"]) {
    const options = { statistic, nClasses: 7, bootstrap: lasting };
    compare(`pawn ${statistic}, gaussian inputs, tied outputs`, () => rust.analyzePawn(mixed, part.x, rounded, options), 1e-11);
  }
  const coarse = part.x.map((v) => Math.floor(4 * v) / 3);
  compare("borgonovo, tied inputs, intervals", () => rust.analyzeBorgonovo(uniform(3), coarse, part.y, { bootstrap: lasting }), 1e-9);
}

// ---------------------------------------------------------------------------

const begin = performance.now();
const { imported, exported } = theModule();
throws("a call before initRust throws", () => rust.analyzeSobol(new Float64Array(8), 2), "initRust");
const names = Object.getOwnPropertyNames(globalThis).length;
await rust.initRust("data:application/wasm;base64,AAAA").then(
  () => check("a file that is not a module is an error", false, "no error"),
  () => check("a file that is not a module is an error", true),
);
await rust.initRust(new URL("missing.wasm", import.meta.url)).then(
  () => check("a missing file is an error", false, "no error"),
  () => check("a missing file is an error", true),
);
await rust.initRust(new Uint8Array(wasm));
check("Rust adds nothing global", Object.getOwnPropertyNames(globalThis).length === names);
pinned();
hardFits();
behaviour();
asBefore();

if (writePins) {
  const lines = Object.entries(pins).map(([name, values]) => `${JSON.stringify(name)}: ${JSON.stringify(values)}`);
  writeFileSync(new URL("pinned.json", import.meta.url), `{\n${lines.join(",\n")}\n}\n`);
}

console.table(times);
console.log(`${wasm.length} bytes, ${imported} imports, ${exported.length} exports: ${exported.join(" ")}`);
console.log(`${passed} checks passed, ${failures.length} failed, ${((performance.now() - begin) / 1000).toFixed(1)} s`);

for (const failure of failures) console.error(`FAILED ${failure}`);
process.exitCode = failures.length ? 1 : 0;
