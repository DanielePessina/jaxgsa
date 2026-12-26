/**
 * Makes the sampling designs, and turns the numbers of an engine into results. It
 * runs in the analysis worker. The page sees only `model.ts` and
 * `studio/engineApi.ts`.
 */

import { sampleEfast, type EfastDesign } from "@/jaxgsa/efast/sample";
import { negligibleVariance } from "@/jaxgsa/borgonovo/analyze";
import { sampleKucherenkoDesign, type KucherenkoDesign } from "@/jaxgsa/kucherenko/sample";
import { sampleMorris, type MorrisDesign } from "@/jaxgsa/morris/sample";
import { sample, type SobolDesign } from "@/jaxgsa/sobol/sample";
import { type ProblemSpec } from "@/jaxgsa/sampling";
import type { Kernels } from "./kernels";
import { failedOutput, throwIfAllFailed, together } from "./perOutput";
import { efastLowNWarning, pceFitWarnings, type SliceFit } from "./analysisGuards";
import type {
  AnalysisResult,
  AnalysisSettings,
  DesignConfig,
  DesignMethod,
  FailedOutput,
  EfastConfig,
  GeneratedDesign,
  GivenDataMethod,
  KucherenkoConfig,
  MorrisConfig,
  ResultSlice,
  SobolConfig,
  YColumn,
  YData,
} from "./model";
import { yColumnLabel } from "./model";

/**
 * Generate a design for the given method. The Sobol' port cannot estimate
 * second-order indices yet, so a `calcSecondOrder` request degrades to the
 * first/total-order layout with a note (the S2 estimator is not ported).
 */
export function generateDesign(
  method: DesignMethod,
  problem: ProblemSpec,
  config: DesignConfig,
): GeneratedDesign {
  const D = problem.names.length;
  const notes: string[] = [];

  if (method === "sobol") {
    // SAFETY: this branch is selected by the method discriminator; callers pass SobolConfig here.
    const cfg = config as SobolConfig;

    if (cfg.calcSecondOrder) {
      notes.push(
        "S2 is not ported yet — the design was generated in first/total-order layout.",
      );
    }

    const port = sample(problem, 0, {
      baseN: cfg.baseN,
      calcSecondOrder: false,
      seed: cfg.seed,
      verbose: false,
    });

    const nRuns = port.samples.length / D;

    return {
      method,
      problem,
      samples: port.samples,
      nRuns,
      nParams: D,
      port,
      summary: [
        ["base_n", String(port.baseN)],
        ["n_expanded", String(port.nExpanded)],
        ["n_runs", String(nRuns)],
        [
          "duplicates removed",
          String(port.nExpanded - nRuns),
        ],
      ],
      notes,
    };
  }

  if (method === "morris") {
    // SAFETY: this branch is selected by the method discriminator; callers pass MorrisConfig here.
    const cfg = config as MorrisConfig;

    const port = sampleMorris(problem, cfg.nTrajectories, {
      nLevels: cfg.nLevels,
      seed: cfg.seed,
      verbose: false,
    });

    const nRuns = port.samples.length / D;

    return {
      method,
      problem,
      samples: port.samples,
      nRuns,
      nParams: D,
      port,
      summary: [
        ["trajectories", String(port.nTrajectories)],
        ["n_levels", String(port.nLevels)],
        ["n_expanded", String(port.nExpanded)],
        ["n_runs", String(nRuns)],
      ],
      notes,
    };
  }

  if (method === "efast") {
    // SAFETY: this branch is selected by the method discriminator; callers pass EfastConfig here.
    const cfg = config as EfastConfig;
    const port = sampleEfast(problem, cfg.nPerCurve, { M: cfg.M, seed: cfg.seed });
    const nRuns = port.samples.length / D;

    return {
      method,
      problem,
      samples: port.samples,
      nRuns,
      nParams: D,
      port,
      summary: [
        ["n_per_curve", String(cfg.nPerCurve)],
        ["M", String(cfg.M)],
        ["n_runs", String(nRuns)],
      ],
      notes: [
        "eFAST has no interval, because each input has one search curve and there is nothing to resample.",
      ],
    };
  }

  // SAFETY: the remaining method branch is Kucherenko and therefore uses KucherenkoConfig.
  const cfg = config as KucherenkoConfig;
  const port = sampleKucherenkoDesign(problem, cfg.nSamples, cfg.seed);
  const nRuns = port.samples.length / D;

  return {
    method,
    problem,
    samples: port.samples,
    nRuns,
    nParams: D,
    port,
    summary: [
      ["base_n", String(port.baseN)],
      ["blocks (2D+1)", String(2 * D + 1)],
      ["n_runs", String(nRuns)],
    ],
    notes,
  };
}

/** Constant, or variance that underflows to 0 in float64, as Python's zero-variance check sees it. */
function varianceState(values: Float64Array): "constant" | "tiny" | null {
  const [first] = values;

  if (first === undefined) return null;
  let low = first;
  let high = first;

  for (const v of values) {
    if (v < low) low = v;

    if (v > high) high = v;
  }

  if (low === high) return "constant";
  let mean = 0;

  for (const v of values) mean += v / values.length;
  let variance = 0;

  for (const v of values) variance += (v - mean) ** 2 / values.length;

  return variance < 2 ** -1022 ? "tiny" : null;
}

function varianceWarning(label: string, state: "constant" | "tiny", outcome: string): string {
  if (state === "constant") return `${label} has zero variance in these rows, so ${outcome}`;

  return `The variance of ${label} is too small to compute in these rows, so ${outcome}`;
}

function result(
  method: string,
  parameters: string[],
  slices: ResultSlice[],
  notes: string[],
  settings: AnalysisSettings,
  warnings: string[] = [],
): AnalysisResult {
  return { method, parameters, slices, notes, settings, warnings };
}

/** Called before each (output, time) slice: slices done, and slices in total. */
export type OnSlice = (done: number, total: number) => void;

/**
 * Run the analysis for a generated design. `y` carries one or more output
 * columns in run_id order (use `parseYColumns` + `alignColumnsByRunId` after
 * an upload). Every (output, time) slice is analyzed independently.
 */
export async function analyzeGenerated(
  kernels: Kernels,
  gen: GeneratedDesign,
  y: YData,
  onSlice?: OnSlice,
): Promise<AnalysisResult> {
  const params = gen.problem.names;
  const failed: FailedOutput[] = [];
  const slices: ResultSlice[] = [];
  const warnings: string[] = [];

  for (const [k, col] of y.columns.entries()) {
    onSlice?.(k, y.columns.length);

    try {
      if (gen.method === "sobol") {
        // SAFETY: the generated design's method discriminator matches its Sobol port.
        const design = gen.port as SobolDesign;

        const { S1, ST } = kernels.sobol(design, col.values);

        slices.push({
          output: col.output,
          time: col.time,
          columns: [
            { key: "S1", label: "S1", values: S1 },
            { key: "ST", label: "ST", values: ST },
          ],
        });
      } else if (gen.method === "morris") {
        // SAFETY: the generated design's method discriminator matches its Morris port.
        const design = gen.port as MorrisDesign;
        const { mu, mu_star, sigma } = kernels.morris(design, col.values);
        slices.push({
          output: col.output,
          time: col.time,
          columns: [
            { key: "mu", label: "mu", values: mu },
            { key: "mu_star", label: "mu*", values: mu_star },
            { key: "sigma", label: "sigma", values: sigma },
          ],
        });
      } else if (gen.method === "efast") {
        // SAFETY: the generated design's method discriminator matches its eFAST port.
        const design = gen.port as EfastDesign;

        const { S1, ST } = await kernels.efast(design, col.values);
        slices.push({
          output: col.output,
          time: col.time,
          columns: [
            { key: "S1", label: "S1", values: S1 },
            { key: "ST", label: "ST", values: ST },
          ],
        });
      } else {
        // SAFETY: the remaining generated design is Kucherenko by the DesignMethod union.
        const design = gen.port as KucherenkoDesign;
        const { S1, ST } = kernels.kucherenko(design.samples, col.values, design.nParams);
        slices.push({
          output: col.output,
          time: col.time,
          columns: [
            { key: "S1", label: "S1", values: S1 },
            { key: "ST", label: "ST", values: ST },
          ],
        });
      }
    } catch (err) {
      failed.push(failedOutput(col, err instanceof Error ? err.message : String(err)));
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

  return { ...result(gen.method, params, slices, gen.notes, Object.fromEntries(gen.summary), warnings), failed };
}

// ---------------------------------------------------------------------------
// Workflow B: given data (surrogates)
// ---------------------------------------------------------------------------

/**
 * Run a PCE or Shapley(PCE) analysis on an arbitrary (X, Y) point cloud.
 * `x` is (N, D) row-major; `y` carries one or more output columns of length
 * N, one slice each.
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

  const params = problem.names;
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

  for (const [k, col] of y.columns.entries()) {
    onSlice?.(k, y.columns.length);

    try {
      if (col.values.length !== N) {
        throw new Error(
          `x has ${N} rows but output "${col.output}" (t${col.time}) has ${col.values.length} values`,
        );
      }

      if (method === "pce" || method === "shapley") {
        sound.push(col);
        const state = varianceState(col.values);

        if (state) states.set(yColumnLabel(col.output, col.time), state);

        continue;
      }

      if (method === "borgonovo") {
        const { delta, S1 } = kernels.borgonovo(problem, xf, col.values);
        slices.push({
          output: col.output,
          time: col.time,
          columns: [
            { key: "delta", label: "delta", values: delta },
            { key: "S1", label: "S1", values: S1 },
          ],
        });

        if (negligibleVariance(col.values)) warnings.push(`${yColumnLabel(col.output, col.time)} has zero variance in these rows, so every index is 0.`);
      } else {
        const { pawn } = kernels.pawn(problem, xf, col.values);
        slices.push({
          output: col.output,
          time: col.time,
          columns: [{ key: "pawn", label: "PAWN", values: pawn }],
        });
      }
    } catch (err) {
      failed.push(failedOutput(col, err instanceof Error ? err.message : String(err)));
    }
  }

  if (!usesOrder) {
    throwIfAllFailed(y.columns, failed);

    return { ...result(method, params, slices, [], {}, warnings), failed };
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
      columns: [
        ...(method === "shapley" ? [{ key: "Sh", label: "Sh", values: fit.Sh }] : []),
        { key: "S1", label: "S1", values: fit.S1 },
        { key: "ST", label: "ST", values: fit.ST },
      ],
      fit: fit.diagnostics,
    });
  }

  throwIfAllFailed(y.columns, failed);

  // The effective order is what was fitted. autoOrder lowers the request when
  // the term count would not fit the sample budget.
  return {
    ...result(
      method,
      params,
      slices,
      [],
      { order: effectiveOrder, order_requested: order },
      [...warnings, ...pceFitWarnings(fits, { requested: order, effective: effectiveOrder, nRows: N })],
    ),
    failed,
  };
}
