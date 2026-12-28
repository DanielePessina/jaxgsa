/**
 * The engine the page uses. Every request gets a new worker, which ends with
 * the request. Memory never builds up between requests, and stopping is
 * immediate: a worker that is computing cannot read a message.
 */

import type { GeneratedDesign, JointIntervals, JointResult, TimedIntervals } from "@/site/model";
import { EngineStartError } from "@/site/engineStart";
import type { AnalysisReply, AnalysisRequest } from "./analysis.worker";
import type { Engine } from "./engineApi";
import { ENGINES, type EngineKey } from "./engines";

const CRASHED = "The calculation stopped. The table may be too large for this browser.";

export function createWorkerEngine(engine: EngineKey): Engine {
  /** Ends the open request, or null when nothing is running. */
  let stop: (() => void) | null = null;

  const cancel = () => stop?.();

  /** Send one request. `onReply` returns true on the last reply. Resolves to false when cancelled. */
  const ask = (request: AnalysisRequest, onReply: (reply: AnalysisReply) => boolean): Promise<boolean> => {
    cancel();

    return new Promise<boolean>((resolve, reject) => {
      const worker = new Worker(new URL("./analysis.worker.ts", import.meta.url), { type: "module" });
      let open = true;

      const close = (settle: () => void) => {
        if (!open) return;
        open = false;
        stop = null;
        worker.terminate();
        settle();
      };

      const fail = (error: Error) => close(() => reject(error));

      stop = () => close(() => resolve(false));

      worker.onmessage = (event: MessageEvent<AnalysisReply>) => {
        // Replies already on their way when the request ended are dropped.
        if (!open) return;
        const reply = event.data;

        if (reply.kind === "failed") fail(new Error(reply.message));
        else if (reply.kind === "load-failed") fail(new EngineStartError(reply.engine, reply.reason, reply.webAssembly && Boolean(globalThis.WebAssembly)));
        else if (onReply(reply)) close(() => resolve(true));
      };

      worker.onerror = () => fail(new Error(CRASHED));
      worker.onmessageerror = () => fail(new Error(CRASHED));

      try {
        worker.postMessage(request);
      } catch {
        fail(new Error(CRASHED));
      }
    });
  };

  return {
    methods: ENGINES[engine].methods,
    cancel,
    generate: async (recipe) => {
      const made: GeneratedDesign[] = [];

      await ask({ kind: "generate", recipe }, (reply) => {
        if (reply.kind === "design") made.push(reply.design);

        return reply.kind === "design";
      });

      if (made.length === 0) throw new Error("Stopped.");

      return made[0];
    },
    run: (job, onProgress, onResult) =>
      ask({ kind: "run", engine, job }, (reply) => {
        if (reply.kind === "progress") onProgress(reply.progress);
        else if (reply.kind === "result") onResult(reply.result);

        return reply.kind === "done";
      }),
    intervals: async (job, resamples, onDraws) => {
      const made: TimedIntervals[] = [];

      await ask({ kind: "intervals", engine, job, resamples }, (reply) => {
        if (reply.kind === "draws") onDraws(reply.share);
        else if (reply.kind === "intervals") made.push(reply.intervals);

        return reply.kind === "intervals";
      });

      return made[0] ?? null;
    },
    joint: async (job) => {
      const made: JointResult[] = [];

      await ask({ kind: "joint", engine, job }, (reply) => {
        if (reply.kind === "joint") made.push(reply.result);

        return reply.kind === "joint";
      });

      return made[0] ?? null;
    },
    jointIntervals: async (job, resamples, onDraws) => {
      const made: JointIntervals[] = [];

      await ask({ kind: "joint-intervals", engine, job, resamples }, (reply) => {
        if (reply.kind === "draws") onDraws(reply.share);
        else if (reply.kind === "joint-intervals") made.push(reply.intervals);

        return reply.kind === "joint-intervals";
      });

      return made[0] ?? null;
    },
  };
}
