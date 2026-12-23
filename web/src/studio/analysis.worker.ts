/** Computes off the main thread, so the page stays usable and work can be stopped. */

import type { AnalysisResult, GeneratedDesign } from "@/site/model";
import type { DesignRecipe } from "@/tables/exportTable";
import { computeDesign, computeJob } from "./compute";
import type { AnalysisJob, Progress } from "./engineApi";

export type AnalysisRequest = { kind: "generate"; recipe: DesignRecipe } | { kind: "run"; job: AnalysisJob };

export type AnalysisReply =
  | { kind: "progress"; progress: Progress }
  | { kind: "result"; result: AnalysisResult }
  | { kind: "design"; design: GeneratedDesign }
  | { kind: "done" }
  | { kind: "failed"; message: string };

const send = (reply: AnalysisReply) => self.postMessage(reply);

self.onmessage = async (event: MessageEvent<AnalysisRequest>) => {
  const request = event.data;

  try {
    if (request.kind === "generate") {
      send({ kind: "design", design: await computeDesign(request.recipe) });
    } else {
      await computeJob(
        request.job,
        (progress) => send({ kind: "progress", progress }),
        (result) => send({ kind: "result", result }),
      );
      send({ kind: "done" });
    }
  } catch (err) {
    send({ kind: "failed", message: err instanceof Error ? err.message : String(err) });
  }
};
