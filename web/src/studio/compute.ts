/** The computing side of the studio. It runs inside `analysis.worker.ts`. */

import { messageOf } from "@/lib/messageOf";
import { analyzeCloud, analyzeGenerated, analyzeJoint, generateDesign } from "@/site/engine";
import { EngineStartError } from "@/site/engineStart";
import type { IntervalKernels, Kernels } from "@/site/kernels";
import type { AnalysisResult, FailedOutput, GeneratedDesign, JointIntervals, JointResult, TimedIntervals, TimedResult, YColumn } from "@/site/model";
import { throwIfAllFailed, together } from "@/site/perOutput";
import type { Intervals } from "@/jaxgsa/bootstrap";
import type { MorrisDesign } from "@/jaxgsa/morris/sample";
import type { SobolDesign } from "@/jaxgsa/sobol/sample";
import type { DesignRecipe } from "@/tables/exportTable";
import { isGiven, METHOD_FACTS } from "./methodFacts";
import type { AnalysisJob, JointJob, Progress } from "./engineApi";
import type { EngineKey } from "./engines";

/** Each engine loads only when it is used. The import and its start are one failure. */
async function load(engine: EngineKey): Promise<Kernels> {
  try {
    if (engine === "rust") return await (await import("@/site/rustKernels")).loadRust();

    return await (await import("@/site/jaxKernels")).loadJax();
  } catch (err) {
    throw new EngineStartError(engine, messageOf(err), Boolean(globalThis.WebAssembly));
  }
}

export function computeDesign(recipe: DesignRecipe): GeneratedDesign {
  return generateDesign(recipe.method, recipe.problem, recipe.config);
}

/** Run the methods in order. Each result is handed over as soon as it is there. */
export async function computeJob(
  engine: EngineKey,
  job: AnalysisJob,
  onProgress: (p: Progress) => void,
  onResult: (r: TimedResult) => void,
): Promise<void> {
  const kernels = await load(engine);
  // Shapley also gives the numbers of PCE, from the same fit. Then one fit is enough.
  const oneFit = job.methods.includes("pce") && job.methods.includes("shapley");
  const methods = oneFit ? job.methods.filter((m) => m !== "pce") : job.methods;

  for (const [step, method] of methods.entries()) {
    const onSlice = (slice: number, slices: number) =>
      onProgress({ method, step, steps: methods.length, slice, slices });

    const began = performance.now();
    const timed = (r: AnalysisResult) => ({ ...r, engine, milliseconds: performance.now() - began });

    try {
      if (isGiven(method)) {
        const result = timed(analyzeCloud(kernels, method, job.problem, job.x, job.y, job.order, onSlice));

        if (oneFit && method === "shapley") onResult(pceFromShapley(result));
        onResult(result);
      } else if (job.design?.method === method) {
        onResult(timed(analyzeGenerated(kernels, job.design, job.y, onSlice)));
      } else {
        throw new Error("this method needs its own sampling design");
      }
    } catch (err) {
      throw new Error(`${METHOD_FACTS[method].title} stopped: ${messageOf(err)}`);
    }
  }
}

const LEVEL = 0.95;

/** Fixed, so that the same table always gives the same intervals. */
const SEED = 0;

/** The intervals of one method, for every output of the job. `onShare` gets the part that is done, 0 to 1. */
export async function computeIntervals(engine: EngineKey, job: AnalysisJob, resamples: number, onShare: (share: number) => void): Promise<TimedIntervals> {
  const { intervals } = await load(engine);

  try {
    return drawIntervals(intervals, job, resamples, onShare);
  } catch (err) {
    throw new Error(`The intervals of ${METHOD_FACTS[job.methods[0]].title} stopped: ${messageOf(err)}`);
  }
}

type Found = Intervals<string> & { weakDraws?: number };

export function drawIntervals(kernels: IntervalKernels, job: AnalysisJob, resamples: number, onShare: (share: number) => void): TimedIntervals {
  const { problem, x, y: { columns }, order, design, methods: [method] } = job;
  const shared = method === "pce" || method === "shapley" || method === "hdmr";
  const failed: FailedOutput[] = [];
  const began = performance.now();

  const options = (output: number) => ({
    resamples, seed: SEED, level: LEVEL,
    onDraws: (done: number) => onShare((output + done / resamples) / (shared ? 1 : columns.length)),
  });

  const one = (values: Float64Array, k: number): Found => {
    if (method === "borgonovo") return kernels.borgonovo(problem, x, values, options(k));

    if (method === "pawn") return kernels.pawn(problem, x, values, options(k));

    if (method === "optimal_transport") return kernels.optimalTransport(problem, x, values, options(k));

    if (method === "rank") return kernels.rank(problem, x, values, options(k));

    if (method === "vkoga") return kernels.vkoga(problem, x, values, options(k));

    if (design?.method !== method) throw new Error("this method needs its own sampling design");

    if (method === "sobol") {
      // SAFETY: the method of the design names its port object.
      return kernels.sobol(design.port as SobolDesign, values, options(k));
    }

    if (method === "morris") {
      // SAFETY: the method of the design names its port object.
      return kernels.morris(design.port as MorrisDesign, values, options(k));
    }

    if (method === "kucherenko") return kernels.kucherenko(values, design.nParams, options(k));
    throw new Error("there is nothing to resample");
  };

  const found: [YColumn, Found][] = shared
    ? together(columns, failed, (ys): Found[] => (method === "hdmr" ? kernels.hdmr(problem, x, ys, options(0)) : kernels.surrogate(problem, x, ys, order, options(0))))
    : columns.flatMap((c, k) => together([c], failed, ([values]) => [one(values, k)]));

  throwIfAllFailed(columns, failed);

  return {
    level: LEVEL, resamples, seed: SEED, failed,
    milliseconds: performance.now() - began,
    droppedDraws: found.reduce((sum, [, f]) => sum + f.droppedDraws, 0),
    weakDraws: found.reduce((sum, [, f]) => sum + (f.weakDraws ?? 0), 0),
    slices: found.map(([{ output, time }, { conf }]) => ({ output, time, conf })),
  };
}

export async function computeJoint(engine: EngineKey, { problem, x, ys }: JointJob): Promise<JointResult> {
  const kernels = await load(engine);
  const began = performance.now();

  return { ...analyzeJoint(kernels, problem, x, ys), milliseconds: performance.now() - began };
}

export async function computeJointIntervals(engine: EngineKey, { problem, x, ys }: JointJob, resamples: number, onShare: (share: number) => void): Promise<JointIntervals> {
  const { intervals } = await load(engine);
  const began = performance.now();
  const found = intervals.jointTransport(problem, x, ys, { resamples, seed: SEED, level: LEVEL, onDraws: (done) => onShare(done / resamples) });

  return { ...found, resamples, milliseconds: performance.now() - began };
}

/** The PCE result inside a Shapley result: S1 and ST of the same fitted polynomial. */
function pceFromShapley<T extends AnalysisResult>(shapley: T): T {
  return {
    ...shapley,
    method: "pce",
    slices: shapley.slices.map((s) => ({ ...s, columns: s.columns.filter((c) => c.key !== "Sh") })),
  };
}
