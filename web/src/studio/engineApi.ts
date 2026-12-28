/**
 * The contract between the page and the code that computes. The page asks an
 * engine which methods it has and never learns how the numbers are made.
 */

import type { ProblemSpec } from "@/jaxgsa/sampling";
import type { GeneratedDesign, JointIntervals, JointResult, TimedIntervals, TimedResult, YData } from "@/site/model";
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

/** Optimal transport of several outputs together. */
export interface JointJob {
  problem: ProblemSpec;
  /** Row-major inputs, (N, D). */
  x: Float64Array;
  /** The outputs, N values each. */
  ys: Float64Array[];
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

export interface Engine {
  /** The methods this engine can compute. */
  readonly methods: readonly MethodKey[];
  /** Rejects when it fails or is cancelled. */
  generate: (recipe: DesignRecipe) => Promise<GeneratedDesign>;
  /** Resolves to false when the job was cancelled. Rejects when a method fails. */
  run: (
    job: AnalysisJob,
    onProgress: (p: Progress) => void,
    onResult: (r: TimedResult) => void,
  ) => Promise<boolean>;
  /** The intervals of one method. PCE and Shapley share theirs. Null when it was cancelled. */
  intervals: (job: AnalysisJob, resamples: number, onDraws: (share: number) => void) => Promise<TimedIntervals | null>;
  /** Null when it was cancelled. */
  joint: (job: JointJob) => Promise<JointResult | null>;
  jointIntervals: (job: JointJob, resamples: number, onDraws: (share: number) => void) => Promise<JointIntervals | null>;
  /** Stop the current work at once. Does nothing when idle. New work also stops the old. */
  cancel: () => void;
}
