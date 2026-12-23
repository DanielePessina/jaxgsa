/** The computing side of the studio. It runs inside `analysis.worker.ts`. */

import { analyzeCloud, analyzeGenerated, generateDesign, initEngine } from "@/site/engine";
import { type AnalysisResult, type GeneratedDesign } from "@/site/model";
import type { DesignRecipe } from "@/tables/exportTable";
import { METHOD_FACTS } from "./methodFacts";
import type { AnalysisJob, Progress } from "./engineApi";

export async function computeDesign(recipe: DesignRecipe): Promise<GeneratedDesign> {
  await initEngine();

  return generateDesign(recipe.method, recipe.problem, recipe.config);
}

/** Run the methods in order. Each result is handed over as soon as it is there. */
export async function computeJob(
  job: AnalysisJob,
  onProgress: (p: Progress) => void,
  onResult: (r: AnalysisResult) => void,
): Promise<void> {
  await initEngine();

  for (const [step, method] of job.methods.entries()) {
    const onSlice = (slice: number, slices: number) =>
      onProgress({ method, step, steps: job.methods.length, slice, slices });

    try {
      if (method === "pce" || method === "shapley" || method === "borgonovo" || method === "pawn") {
        onResult(analyzeCloud(method, job.problem, job.x, job.y, job.order, onSlice));
      } else if (job.design?.method === method) {
        onResult(await analyzeGenerated(job.design, job.y, onSlice));
      } else {
        throw new Error("this method needs its own run table");
      }
    } catch (err) {
      throw new Error(`${METHOD_FACTS[method].title} stopped: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
}
