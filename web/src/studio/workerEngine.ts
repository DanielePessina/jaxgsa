import { computeDesign, computeJob } from "./compute";
import { DESIGN_METHODS, GIVEN_METHODS } from "./methodFacts";
import type { Engine } from "./engineApi";

/** PLACEHOLDER: computes on the page until the worker is in. */
export function createWorkerEngine(): Engine {
  return {
    methods: [...DESIGN_METHODS, ...GIVEN_METHODS],
    generate: computeDesign,
    run: async (job, onProgress, onResult) => {
      await computeJob(job, onProgress, onResult);

      return true;
    },
    cancel: () => {},
  };
}
