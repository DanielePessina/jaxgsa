/** The computing side of the studio. It runs inside `analysis.worker.ts`. */

import { analyzeCloud, analyzeGenerated, generateDesign } from "@/site/engine";
import type { Kernels } from "@/site/kernels";
import type { AnalysisResult, GeneratedDesign, TimedResult } from "@/site/model";
import type { DesignRecipe } from "@/tables/exportTable";
import { METHOD_FACTS } from "./methodFacts";
import type { AnalysisJob, Progress } from "./engineApi";
import type { EngineKey } from "./engines";

/** Each engine loads only when it is used. */
const LOAD: Record<EngineKey, () => Promise<Kernels>> = {
  jax: async () => (await import("@/site/jaxKernels")).loadJax(),
  blood: async () => (await import("@/site/bloodKernels")).loadBlood(),
};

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
  const kernels = await LOAD[engine]();
  // Shapley also gives the numbers of PCE, from the same fit. Then one fit is enough.
  const oneFit = job.methods.includes("pce") && job.methods.includes("shapley");
  const methods = oneFit ? job.methods.filter((m) => m !== "pce") : job.methods;

  for (const [step, method] of methods.entries()) {
    const onSlice = (slice: number, slices: number) =>
      onProgress({ method, step, steps: methods.length, slice, slices });

    const began = performance.now();
    const timed = (r: AnalysisResult) => ({ ...r, engine, milliseconds: performance.now() - began });

    try {
      if (method === "pce" || method === "shapley" || method === "borgonovo" || method === "pawn") {
        const result = timed(analyzeCloud(kernels, method, job.problem, job.x, job.y, job.order, onSlice));

        if (oneFit && method === "shapley") onResult(pceFromShapley(result));
        onResult(result);
      } else if (job.design?.method === method) {
        onResult(timed(await analyzeGenerated(kernels, job.design, job.y, onSlice)));
      } else {
        throw new Error("this method needs its own run table");
      }
    } catch (err) {
      throw new Error(`${METHOD_FACTS[method].title} stopped: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
}

/** The PCE result inside a Shapley result: S1 and ST of the same fitted polynomial. */
export function pceFromShapley<T extends AnalysisResult>(shapley: T): T {
  return {
    ...shapley,
    method: "pce",
    slices: shapley.slices.map((s) => ({ ...s, columns: s.columns.filter((c) => c.key !== "Sh") })),
  };
}
