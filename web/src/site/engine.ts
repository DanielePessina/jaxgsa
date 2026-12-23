/**
 * The jax-js engine: device start-up, and the thin wrappers that call the
 * method ports. It runs in the analysis worker. The page never imports it;
 * it sees only `model.ts` and `studio/engineApi.ts`.
 *
 * Ownership rule (see web/docs/PLAN-WASM.md): every port call consumes its input
 * arrays. The analyze ports build their own device copies from the host
 * arrays they receive, and `analyzeKucherenko` additionally consumes the
 * `np.Array` objects this module builds — so each workflow call creates
 * fresh arrays and never reuses a device buffer across calls.
 */

import { defaultDevice, init, numpy as np } from "@jax-js/jax";
import { analyzeBorgonovo, type BorgonovoIndices } from "@/jaxgsa/borgonovo/analyze";
import { analyzeEfast } from "@/jaxgsa/efast/analyze";
import { sampleEfast, type EfastDesign } from "@/jaxgsa/efast/sample";
import { analyzeKucherenko } from "@/jaxgsa/kucherenko";
import { sampleKucherenkoDesign, type KucherenkoDesign } from "@/jaxgsa/kucherenko/sample";
import { analyzeMorris, type MorrisMeasures } from "@/jaxgsa/morris/analyze";
import { sampleMorris, type MorrisDesign } from "@/jaxgsa/morris/sample";
import { analyzePawn, type PawnIndices } from "@/jaxgsa/pawn/analyze";
import { analyzePce, type PceIndices } from "@/jaxgsa/pce/analyze";
import { analyzeSobol, type SobolIndices } from "@/jaxgsa/sobol/analyze";
import { sample, type SobolDesign } from "@/jaxgsa/sobol/sample";
import { type ProblemSpec } from "@/jaxgsa/sampling";
import { analyzeShapleyPce, type ShapleyPceResult } from "@/jaxgsa/shapley/analyze";
import { efastLowNWarning, pceFitWarnings, type SliceFit } from "./analysisGuards";
import type {
  AnalysisResult,
  AnalysisSettings,
  DesignConfig,
  DesignMethod,
  EfastConfig,
  GeneratedDesign,
  GivenDataMethod,
  KucherenkoConfig,
  MorrisConfig,
  ResultSlice,
  SobolConfig,
  YData,
} from "./model";
import { yColumnLabel } from "./model";

// ---------------------------------------------------------------------------
// Device bootstrap
// ---------------------------------------------------------------------------

let started: Promise<void> | null = null;

/**
 * Start the jax-js runtime once, on the `wasm` device. It computes in float64,
 * which the comparison with Python needs. WebGPU has float32 only, so the
 * graphics card is never asked for.
 */
export function initEngine(): Promise<void> {
  started ??= init("wasm").then(() => {
    defaultDevice("wasm");
  });

  return started;
}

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
        "eFAST has no bootstrap by design: a search curve is an ordered sweep, " +
          "so dropping a point changes what the Fourier transform computes.",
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
 * an upload). Every (output, time) slice is analyzed independently through
 * the scalar ports. Fresh device arrays are built per port call; nothing is
 * reused.
 */
export async function analyzeGenerated(
  gen: GeneratedDesign,
  y: YData,
  onSlice?: OnSlice,
): Promise<AnalysisResult> {
  const params = gen.problem.names;
  const slices: ResultSlice[] = [];

  for (const [k, col] of y.columns.entries()) {
    onSlice?.(k, y.columns.length);

    if (gen.method === "sobol") {
      // SAFETY: the generated design's method discriminator matches its Sobol port.
      const design = gen.port as SobolDesign;

      const { S1, ST }: SobolIndices = analyzeSobol(col.values, design.nParams, {
        expandedToUnique: design.expandedToUnique,
      });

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
      const { mu, mu_star, sigma }: MorrisMeasures = analyzeMorris(design, col.values);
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

      const { S1, ST } = await analyzeEfast(design, col.values);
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
      const nRuns = design.samples.length / design.nParams;

      // SAFETY: generated design samples are stored as host Float64Array values.
      const xNp = np
        .array(design.samples as Float64Array<ArrayBuffer>, { dtype: np.float64 })
        .reshape([nRuns, design.nParams]);

      // SAFETY: normalized Y columns own host Float64Array values.
      const yNp = np.array(col.values as Float64Array<ArrayBuffer>, {
        dtype: np.float64,
      });

      const { S1, ST } = analyzeKucherenko(xNp, yNp);
      slices.push({
        output: col.output,
        time: col.time,
        columns: [
          { key: "S1", label: "S1", values: S1 },
          { key: "ST", label: "ST", values: ST },
        ],
      });
    }
  }

  const warnings: string[] = [];

  if (gen.method === "efast") {
    // SAFETY: the generated design's method discriminator matches its eFAST port.
    const hint = efastLowNWarning((gen.port as EfastDesign).nPerCurve);

    if (hint) warnings.push(hint);
  }

  return result(gen.method, params, slices, gen.notes, Object.fromEntries(gen.summary), warnings);
}

// ---------------------------------------------------------------------------
// Workflow B: given data (surrogates)
// ---------------------------------------------------------------------------

/**
 * Run a PCE or Shapley(PCE) analysis on an arbitrary (X, Y) point cloud.
 * `x` is (N, D) row-major; `y` carries one or more output columns of length
 * N. Each (output, time) slice is analyzed independently. Each port call
 * builds its own device arrays from the host inputs.
 */
export function analyzeCloud(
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
  const fits: SliceFit[] = [];
  let effectiveOrder = order;

  for (const [k, col] of y.columns.entries()) {
    onSlice?.(k, y.columns.length);

    if (col.values.length !== N) {
      throw new Error(
        `x has ${N} rows but output "${col.output}" (t${col.time}) has ${col.values.length} values`,
      );
    }

    if (method === "pce") {
      const fit: PceIndices = analyzePce(problem, xf, col.values, { order, diagnostics: true });
      effectiveOrder = fit.order;

      if (fit.diagnostics) {
        fits.push({ ...fit.diagnostics, label: yColumnLabel(col.output, col.time) });
      }

      slices.push({
        output: col.output,
        time: col.time,
        columns: [
          { key: "S1", label: "S1", values: fit.S1 },
          { key: "ST", label: "ST", values: fit.ST },
        ],
        fit: fit.diagnostics,
      });
    } else if (method === "shapley") {
      const fit: ShapleyPceResult = analyzeShapleyPce(problem, xf, col.values, {
        order,
        diagnostics: true,
      });

      effectiveOrder = fit.order;

      if (fit.diagnostics) {
        fits.push({ ...fit.diagnostics, label: yColumnLabel(col.output, col.time) });
      }

      slices.push({
        output: col.output,
        time: col.time,
        columns: [
          { key: "Sh", label: "Sh", values: fit.Sh },
          { key: "S1", label: "S1", values: fit.S1 },
          { key: "ST", label: "ST", values: fit.ST },
        ],
        fit: fit.diagnostics,
      });
    } else if (method === "borgonovo") {
      const { delta, S1 }: BorgonovoIndices = analyzeBorgonovo(problem, xf, col.values);
      slices.push({
        output: col.output,
        time: col.time,
        columns: [
          { key: "delta", label: "delta", values: delta },
          { key: "S1", label: "S1", values: S1 },
        ],
      });
    } else {
      const { pawn }: PawnIndices = analyzePawn(problem, xf, col.values);
      slices.push({
        output: col.output,
        time: col.time,
        columns: [{ key: "pawn", label: "PAWN", values: pawn }],
      });
    }
  }

  if (!usesOrder) return result(method, params, slices, [], {});

  // The effective order is what was fitted. autoOrder lowers the request when
  // the term count would not fit the sample budget.
  return result(
    method,
    params,
    slices,
    [],
    { order: effectiveOrder, order_requested: order },
    pceFitWarnings(fits, { requested: order, effective: effectiveOrder, nRows: N }),
  );
}
