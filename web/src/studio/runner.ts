/** The contract between the page and the code that computes. */

import type { ProblemSpec } from "@/jaxgsa/sampling";
import type { AnalysisResult, GeneratedDesign, YData } from "@/site/engine";
import type { DesignRecipe } from "@/tables/exportTable";
import type { MethodKey } from "./methodFacts";

export interface AnalysisJob {
  problem: ProblemSpec;
  /** The full design, when every run has an output. Null for any other rows. */
  design: GeneratedDesign | null;
  /** Row-major inputs, (N, D). */
  x: Float64Array;
  y: YData;
  methods: MethodKey[];
  order: number;
}

export interface Progress {
  method: MethodKey;
  /** Position of the method in the job, from 0. */
  step: number;
  steps: number;
  /** Outputs finished within this method, and in total. */
  slice: number;
  slices: number;
}

export interface Runner {
  generate: (recipe: DesignRecipe) => Promise<GeneratedDesign>;
  /** Resolves to false when the job was cancelled. Rejects when a method fails. */
  run: (
    job: AnalysisJob,
    onProgress: (p: Progress) => void,
    onResult: (r: AnalysisResult) => void,
  ) => Promise<boolean>;
  /** Stop the current work at once. */
  cancel: () => void;
}
