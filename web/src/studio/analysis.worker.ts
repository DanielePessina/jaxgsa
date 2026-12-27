/** Computes off the main thread, so the page stays usable and work can be stopped. */

import { messageOf } from "@/lib/messageOf";
import type { GeneratedDesign, TimedIntervals, TimedResult } from "@/site/model";
import { EngineStartError } from "@/site/engineStart";
import type { DesignRecipe } from "@/tables/exportTable";
import { computeDesign, computeIntervals, computeJob } from "./compute";
import type { AnalysisJob, Progress } from "./engineApi";
import type { EngineKey } from "./engines";

export type AnalysisRequest =
  | { kind: "generate"; recipe: DesignRecipe }
  | { kind: "run"; engine: EngineKey; job: AnalysisJob }
  | { kind: "intervals"; engine: EngineKey; job: AnalysisJob; resamples: number };

export type AnalysisReply =
  | { kind: "progress"; progress: Progress }
  | { kind: "result"; result: TimedResult }
  | { kind: "design"; design: GeneratedDesign }
  | { kind: "draws"; share: number }
  | { kind: "intervals"; intervals: TimedIntervals }
  | { kind: "done" }
  | { kind: "load-failed"; engine: EngineKey; reason: string; webAssembly: boolean }
  | { kind: "failed"; message: string };

const send = (reply: AnalysisReply) => self.postMessage(reply);

self.onmessage = async (event: MessageEvent<AnalysisRequest>) => {
  const request = event.data;

  try {
    if (request.kind === "generate") {
      send({ kind: "design", design: computeDesign(request.recipe) });
    } else if (request.kind === "intervals") {
      send({ kind: "intervals", intervals: await computeIntervals(request.engine, request.job, request.resamples, (share) => send({ kind: "draws", share })) });
    } else {
      await computeJob(
        request.engine,
        request.job,
        (progress) => send({ kind: "progress", progress }),
        (result) => send({ kind: "result", result }),
      );
      send({ kind: "done" });
    }
  } catch (err) {
    if (err instanceof EngineStartError) send({ kind: "load-failed", engine: err.engine, reason: err.reason, webAssembly: err.webAssembly });
    else send({ kind: "failed", message: messageOf(err) });
  }
};
