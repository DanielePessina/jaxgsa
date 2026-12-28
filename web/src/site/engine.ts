/**
 * Makes the sampling designs, and turns the numbers of an engine into results. It
 * runs in the analysis worker. The page sees only `model.ts` and
 * `studio/engineApi.ts`.
 */

import { messageOf } from "@/lib/messageOf";
import { generator } from "@/jaxgsa/bootstrap";
import { sampleEfast, type EfastDesign } from "@/jaxgsa/efast/sample";
import { negligibleVariance } from "@/jaxgsa/borgonovo/analyze";
import { hasNearTies, PERMUTATIONS, type HsicIndices } from "@/jaxgsa/hsic/analyze";
import { varianceState } from "@/jaxgsa/moments";
import { sampleKucherenkoDesign } from "@/jaxgsa/kucherenko/sample";
import { sampleMorris, type MorrisDesign } from "@/jaxgsa/morris/sample";
import { sample, type SobolDesign } from "@/jaxgsa/sobol/sample";
import { splitmix32 } from "@/jaxgsa/sobol/sampler";
import { transformSamples, type ProblemSpec } from "@/jaxgsa/sampling";
import type { Kernels, Shares } from "./kernels";
import { failedOutput, throwIfAllFailed, together } from "./perOutput";
import { efastLowNWarning, hdmrFitWarnings, pceFitWarnings, vkogaFitWarnings, type SliceFit } from "./analysisGuards";
import type {
  AnalysisResult,
  DesignConfig,
  DesignKind,
  FailedOutput,
  EfastConfig,
  GeneratedDesign,
  GivenDataMethod,
  KucherenkoConfig,
  MorrisConfig,
  PortDesign,
  RandomConfig,
  ResultColumn,
  ResultSlice,
  SobolConfig,
  YColumn,
  YData,
} from "./model";
import { yColumnLabel } from "./model";

/** Independent uniform draws, moved to the distribution of each input. The intervals use another generator, so their draws have nothing to do with these. */
function sampleRandom(problem: ProblemSpec, { nSamples, seed }: RandomConfig) {
  const next = splitmix32(seed);

  return { samples: transformSamples(problem, Float64Array.from({ length: nSamples * problem.names.length }, () => next() / 4294967296)) };
}

/**
 * Generate a design for the given method. The Sobol' port cannot estimate
 * second-order indices yet, so a `calcSecondOrder` request degrades to the
 * first/total-order layout with a note (the S2 estimator is not ported).
 */
export function generateDesign(
  method: DesignKind,
  problem: ProblemSpec,
  config: DesignConfig,
): GeneratedDesign {
  const runs = (port: PortDesign) => port.samples.length / problem.names.length;

  const design = (port: PortDesign, summary: [string, string][], notes: string[] = []): GeneratedDesign => ({
    method,
    problem,
    samples: port.samples,
    nRuns: runs(port),
    nParams: problem.names.length,
    port,
    summary,
    notes,
  });

  if (method === "random") {
    // SAFETY: this branch is selected by the method discriminator; callers pass RandomConfig here.
    const port = sampleRandom(problem, config as RandomConfig);

    return design(port, [["n_runs", String(runs(port))]]);
  }

  if (method === "sobol") {
    // SAFETY: this branch is selected by the method discriminator; callers pass SobolConfig here.
    const cfg = config as SobolConfig;

    const port = sample(problem, 0, {
      baseN: cfg.baseN,
      calcSecondOrder: false,
      seed: cfg.seed,
      verbose: false,
    });

    const notes = cfg.calcSecondOrder ? ["S2 is not ported yet — the design was generated in first/total-order layout."] : [];

    return design(port, [
      ["base_n", String(port.baseN)],
      ["n_expanded", String(port.nExpanded)],
      ["n_runs", String(runs(port))],
      ["duplicates removed", String(port.nExpanded - runs(port))],
    ], notes);
  }

  if (method === "morris") {
    // SAFETY: this branch is selected by the method discriminator; callers pass MorrisConfig here.
    const cfg = config as MorrisConfig;

    const port = sampleMorris(problem, cfg.nTrajectories, {
      nLevels: cfg.nLevels,
      seed: cfg.seed,
      verbose: false,
    });

    return design(port, [
      ["trajectories", String(port.nTrajectories)],
      ["n_levels", String(port.nLevels)],
      ["n_expanded", String(port.nExpanded)],
      ["n_runs", String(runs(port))],
    ]);
  }

  if (method === "efast") {
    // SAFETY: this branch is selected by the method discriminator; callers pass EfastConfig here.
    const cfg = config as EfastConfig;
    const port = sampleEfast(problem, cfg.nPerCurve, { M: cfg.M, seed: cfg.seed });

    return design(port, [
      ["n_per_curve", String(cfg.nPerCurve)],
      ["M", String(cfg.M)],
      ["n_runs", String(runs(port))],
    ], ["eFAST has no interval, because each input has one search curve and there is nothing to resample."]);
  }

  // SAFETY: the remaining method branch is Kucherenko and therefore uses KucherenkoConfig.
  const cfg = config as KucherenkoConfig;
  const port = sampleKucherenkoDesign(problem, cfg.nSamples, cfg.seed);

  return design(port, [
    ["base_n", String(port.baseN)],
    ["blocks (2D+1)", String(2 * port.nParams + 1)],
    ["n_runs", String(runs(port))],
  ]);
}

function varianceWarning(label: string, state: "constant" | "tiny", outcome: string): string {
  if (state === "constant") return `${label} has zero variance in these rows, so ${outcome}`;

  return `The variance of ${label} is too small to compute in these rows, so ${outcome}`;
}

const column = (key: string, values: Float64Array, label = key): ResultColumn => ({ key, label, values });

const shares = ({ S1, ST }: Shares) => [column("S1", S1), column("ST", ST)];

/** The measures of one output of a design. */
function designColumns(kernels: Kernels, { method, port, nParams }: GeneratedDesign, y: Float64Array): ResultColumn[] {
  if (method === "sobol") {
    // SAFETY: the method discriminator of the generated design matches its port.
    return shares(kernels.sobol(port as SobolDesign, y));
  }

  if (method === "morris") {
    // SAFETY: the method discriminator of the generated design matches its port.
    const { mu, mu_star, sigma } = kernels.morris(port as MorrisDesign, y);

    return [column("mu", mu), column("mu_star", mu_star, "mu*"), column("sigma", sigma)];
  }

  if (method === "efast") {
    // SAFETY: the method discriminator of the generated design matches its port.
    return shares(kernels.efast(port as EfastDesign, y));
  }

  return shares(kernels.kucherenko(port.samples, y, nParams));
}

/** Called before each (output, time) slice: slices done, and slices in total. */
export type OnSlice = (done: number, total: number) => void;

/**
 * Run the analysis for a generated design. `y` carries one or more output
 * columns in run_id order. Every (output, time) slice is analyzed independently.
 */
export function analyzeGenerated(
  kernels: Kernels,
  gen: GeneratedDesign,
  y: YData,
  onSlice?: OnSlice,
): AnalysisResult {
  const failed: FailedOutput[] = [];
  const slices: ResultSlice[] = [];
  const warnings: string[] = [];

  for (const [k, col] of y.columns.entries()) {
    onSlice?.(k, y.columns.length);

    try {
      slices.push({ output: col.output, time: col.time, columns: designColumns(kernels, gen, col.values) });
    } catch (err) {
      failed.push(failedOutput(col, messageOf(err)));
      continue;
    }

    const state = varianceState(col.values);

    if (state) {
      const label = yColumnLabel(col.output, col.time);

      const outcome =
        gen.method === "morris"
          ? state === "constant"
            ? "the screening measures are 0."
            : "mu and mu* are very small and sigma is 0."
          : "every index is NaN.";

      warnings.push(varianceWarning(label, state, outcome));
    }
  }

  throwIfAllFailed(y.columns, failed);

  if (gen.method === "efast") {
    // SAFETY: the generated design's method discriminator matches its eFAST port.
    const hint = efastLowNWarning((gen.port as EfastDesign).nPerCurve);

    if (hint) warnings.push(hint);
  }

  return { method: gen.method, parameters: gen.problem.names, slices, notes: gen.notes, settings: Object.fromEntries(gen.summary), warnings, failed };
}

/**
 * The table with one more input that has nothing to do with the output: the row
 * numbers in a random order. Its index is the noise floor, `ot_dummy` in Python.
 * The order is fixed, so both engines get the same one.
 */
function withNoise({ names, marginals }: ProblemSpec, x: Float64Array): [ProblemSpec, Float64Array] {
  const D = names.length;
  const N = x.length / D;
  const order = Array.from({ length: N }, (_, i) => i);
  const next = generator(0);

  for (let i = N - 1; i > 0; i--) {
    const j = next() % (i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }

  const wide = new Float64Array(N * (D + 1));

  for (let i = 0; i < N; i++) {
    wide.set(x.subarray(i * D, (i + 1) * D), i * (D + 1));
    wide[i * (D + 1) + D] = order[i];
  }

  return [{ names: [...names, "noise"], marginals: [...marginals, { kind: "uniform", low: 0, high: N }] }, wide];
}

/** Optimal transport of all `ys` together, with its noise floor. */
export function analyzeJoint(kernels: Kernels, problem: ProblemSpec, x: Float64Array, ys: Float64Array[]) {
  const D = problem.names.length;
  const { ot, advective, diffusive, S1, solves, unsolved } = kernels.jointTransport(...withNoise(problem, x), ys);

  return {
    columns: [
      ...Object.entries({ ot, advective, diffusive, S1 }).map(([key, values]) => column(key, values.slice(0, D))),
      column("ot_dummy", new Float64Array(D).fill(ot[D]), "noise floor"),
    ],
    solves, unsolved,
  };
}

/** What a reader of the HSIC numbers must know about these rows. */
function hsicWarnings({ names }: ProblemSpec, x: Float64Array, y: Float64Array, label: string, { R2, T }: HsicIndices): string[] {
  const inputs = names.map((name, j) => ({ name, values: Float64Array.from({ length: y.length }, (_, i) => x[i * names.length + j]) }));
  const still = inputs.flatMap(({ name, values }) => (values.every((v) => v === values[0]) ? [name] : []));
  const tied = [...inputs, { name: label, values: y }].flatMap(({ name, values }) => (hasNearTies(values) ? [name] : []));
  const lost = names.filter((_, j) => Number.isNaN(R2[j]));

  return [
    ...(still.length > 0 ? [`${still.join(", ")}: the same value in every row, so R2 is 0.`] : []),
    ...(tied.length > 0 ? [`${tied.join(", ")}: most values are almost equal, but not exactly. HSIC then only sees whether two values are almost equal, and small changes in the rows change its numbers.`] : []),
    ...(lost.length > 0 ? [`${lost.join(", ")}: no R2, because rounding hides it. This happens when the values lie far outside the range of the input.`] : []),
    ...(lost.length === 0 && T.some(Number.isNaN) ? [`${label} has no T, because the dependence on all inputs together rounds to 0.`] : []),
  ];
}

/**
 * Run a method that takes any rows on an (X, Y) point cloud. `x` is (N, D)
 * row-major; `y` carries one or more output columns of length N, one slice
 * each. `order` is for PCE and Shapley only.
 */
export function analyzeCloud(
  kernels: Kernels,
  method: GivenDataMethod,
  problem: ProblemSpec,
  x: Float64Array | number[],
  y: YData,
  order: number,
  onSlice?: OnSlice,
): AnalysisResult {
  const usesOrder = method === "pce" || method === "shapley";

  if (usesOrder && (!Number.isInteger(order) || order < 1)) {
    throw new Error(`order must be a whole number >= 1, got ${order}`);
  }

  const xf = x instanceof Float64Array ? x : Float64Array.from(x);
  const N = xf.length / problem.names.length;

  if (!Number.isInteger(N)) {
    throw new Error(
      `x has ${xf.length} values, not a multiple of D=${problem.names.length}`,
    );
  }

  const slices: ResultSlice[] = [];
  const failed: FailedOutput[] = [];
  const warnings: string[] = [];
  /** Outputs with a value for every row, for the shared fit. */
  const sound: YColumn[] = [];
  const fits: SliceFit[] = [];
  const states = new Map<string, "constant" | "tiny">();
  let effectiveOrder = order;
  const D = problem.names.length;
  const noisy = method === "optimal_transport" ? withNoise(problem, xf) : null;

  for (const [k, col] of y.columns.entries()) {
    onSlice?.(k, y.columns.length);

    try {
      if (col.values.length !== N) {
        throw new Error(
          `x has ${N} rows but output "${col.output}" (t${col.time}) has ${col.values.length} values`,
        );
      }

      if (usesOrder || method === "hdmr") {
        sound.push(col);
        const state = varianceState(col.values);

        if (state) states.set(yColumnLabel(col.output, col.time), state);

        continue;
      }

      if (method === "borgonovo") {
        const { delta, S1 } = kernels.borgonovo(problem, xf, col.values);
        slices.push({ output: col.output, time: col.time, columns: [column("delta", delta), column("S1", S1)] });

        if (negligibleVariance(col.values)) warnings.push(`${yColumnLabel(col.output, col.time)} has zero variance in these rows, so every index is 0.`);
      } else if (noisy) {
        const { ot, advective, diffusive, S1 } = kernels.optimalTransport(...noisy, col.values);

        slices.push({
          output: col.output, time: col.time,
          columns: [
            ...Object.entries({ ot, advective, diffusive, S1 }).map(([key, values]) => column(key, values.slice(0, D))),
            column("ot_dummy", new Float64Array(D).fill(ot[D]), "noise floor"),
          ],
        });

        if (negligibleVariance(col.values)) warnings.push(`${yColumnLabel(col.output, col.time)} has zero variance in these rows, so every index is 0.`);
      } else if (method === "rank") {
        slices.push({ output: col.output, time: col.time, columns: [column("S1", kernels.rank(problem, xf, col.values).S1)] });
        const state = varianceState(col.values);

        if (state) warnings.push(varianceWarning(yColumnLabel(col.output, col.time), state, "every index is NaN."));
      } else if (method === "vkoga") {
        const { diagnostics, ...found } = kernels.vkoga(problem, xf, col.values);
        const label = yColumnLabel(col.output, col.time);
        const state = varianceState(col.values);
        slices.push({ output: col.output, time: col.time, columns: shares(found), fit: { cvRmse: diagnostics.cvRmse, stdY: diagnostics.stdY } });
        warnings.push(...(state ? [varianceWarning(label, state, "every index is NaN.")] : vkogaFitWarnings(diagnostics, label)));
      } else if (method === "hsic") {
        const found = kernels.hsic(problem, xf, col.values);
        const label = yColumnLabel(col.output, col.time);
        const state = varianceState(col.values);
        slices.push({ output: col.output, time: col.time, columns: [column("R2", found.R2), column("T", found.T), column("p_values", found.p_values, "p-value")] });
        warnings.push(...(state ? [varianceWarning(label, state, "every index is NaN.")] : hsicWarnings(problem, xf, col.values, label, found)));
      } else {
        const { pawn } = kernels.pawn(problem, xf, col.values);
        slices.push({ output: col.output, time: col.time, columns: [column("pawn", pawn, "PAWN")] });
      }
    } catch (err) {
      failed.push(failedOutput(col, messageOf(err)));
    }
  }

  if (method === "hdmr") {
    const found = together(sound, failed, (ys) => kernels.hdmr(problem, xf, ys)).map(([{ output, time }, fit]) => ({ output, time, fit, label: yColumnLabel(output, time) }));
    throwIfAllFailed(y.columns, failed);

    return {
      method,
      parameters: problem.names,
      slices: found.map(({ output, time, fit }) => ({ output, time, columns: shares(fit), fit: fit.diagnostics })),
      notes: [],
      settings: { order: Math.min(2, D), n_intervals: 2 },
      warnings: [
        ...found.flatMap(({ label }) => (states.has(label) ? [varianceWarning(label, states.get(label)!, "every index is NaN.")] : [])),
        ...hdmrFitWarnings(found.map(({ label, fit }) => ({ ...fit.diagnostics, label })), N, D),
      ],
      failed,
    };
  }

  if (!usesOrder) {
    throwIfAllFailed(y.columns, failed);

    return { method, parameters: problem.names, slices, notes: [], settings: method === "hsic" ? { permutations: PERMUTATIONS } : {}, warnings: [...new Set(warnings)], failed };
  }

  // Outputs of one table can share a part of the fit, so an engine gets them together.
  for (const [{ output, time }, fit] of together(sound, failed, (ys) => kernels.surrogate(problem, xf, ys, order))) {
    effectiveOrder = fit.order;
    const label = yColumnLabel(output, time);
    const state = states.get(label);

    if (state) warnings.push(varianceWarning(label, state, "every index is NaN."));

    if (fit.diagnostics) fits.push({ ...fit.diagnostics, label });

    slices.push({
      output, time,
      columns: [...(method === "shapley" ? [column("Sh", fit.Sh)] : []), ...shares(fit)],
      fit: fit.diagnostics,
    });
  }

  throwIfAllFailed(y.columns, failed);

  // The effective order is what was fitted. autoOrder lowers the request when
  // the term count would not fit the sample budget.
  return {
    method,
    parameters: problem.names,
    slices,
    notes: [],
    settings: { order: effectiveOrder, order_requested: order },
    warnings: [...warnings, ...pceFitWarnings(fits, { requested: order, effective: effectiveOrder, nRows: N })],
    failed,
  };
}
