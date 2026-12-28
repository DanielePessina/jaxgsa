/**
 * What the page and the compute engine say to each other: designs, outputs
 * and results as plain numbers. Nothing here knows how the numbers are made.
 */

import type { EfastDesign } from "@/jaxgsa/efast/sample";
import type { KucherenkoDesign } from "@/jaxgsa/kucherenko/sample";
import type { MorrisDesign } from "@/jaxgsa/morris/sample";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import type { SobolDesign } from "@/jaxgsa/sobol/sample";

/** One output column of a Y upload: an output at a single time point. */
export interface YColumn {
  output: string;
  time: number;
  /** One value per run, in upload row order (unaligned). */
  values: Float64Array;
}

/** The normalized Y upload: every (output, time) slice of the model outputs. */
export interface YData {
  columns: YColumn[];
  rowCount: number;
  label: string;
}

/** The `_t{time}` suffix. Time coordinates may be any finite decimal. */
const TIME_SUFFIX_RE = /^(.+)_t([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$/;

/**
 * Classify one output column name per the `_t{time}` exchange contract:
 * `<output>_t<number>` names that output at an arbitrary time coordinate;
 * anything else is `<name>` at time 0. A numeric `_t...` suffix is reserved —
 * an output literally named e.g. `foo_t2` must be written `foo_t2_t0`.
 */
export function classifyYColumn(name: string) {
  const m = TIME_SUFFIX_RE.exec(name);

  if (m) {
    const time = Number(m[2]);

    return { output: m[1], time: Object.is(time, -0) ? 0 : time };
  }

  return { output: name, time: 0 };
}

/** Stable display label for a parsed column (round-trips the source header). */
export function yColumnLabel(output: string, time: number): string {
  return time === 0 ? output : `${output}_t${time}`;
}

export type DesignMethod = "sobol" | "morris" | "kucherenko" | "efast";

/** What a sampling design can be: the runs of one method, or independent draws for every method that takes any rows. */
export type DesignKind = "random" | DesignMethod;

export type GivenDataMethod = "pce" | "shapley" | "borgonovo" | "pawn" | "optimal_transport" | "rank" | "hsic" | "hdmr" | "vkoga";

export interface RandomConfig {
  nSamples: number;
  seed: number;
}

export interface SobolConfig {
  baseN: number;
  calcSecondOrder: boolean;
  seed: number;
}

export interface MorrisConfig {
  nTrajectories: number;
  nLevels: number;
  seed: number;
}

export interface KucherenkoConfig {
  nSamples: number;
  seed: number;
}

export interface EfastConfig {
  nPerCurve: number;
  M: number;
  seed: number;
}

export type DesignConfig = RandomConfig | SobolConfig | MorrisConfig | KucherenkoConfig | EfastConfig;

/** Independent draws need nothing but their rows. */
export interface RandomDesign {
  samples: Float64Array;
}

export type PortDesign = RandomDesign | SobolDesign | MorrisDesign | KucherenkoDesign | EfastDesign;

export interface GeneratedDesign {
  method: DesignKind;
  problem: ProblemSpec;
  /** Rows in physical units, (nRuns, D) row-major; row index == run_id. */
  samples: Float64Array;
  nRuns: number;
  nParams: number;
  /** The port object the analysis step consumes. */
  port: PortDesign;
  /** Key/value summary rows for the UI (base_n, trajectories, ...). */
  summary: [string, string][];
  notes: string[];
}

/** How well a fitted polynomial matches one output slice. */
export interface FitQuality {
  /** Sample variance of the fitted values over the sample variance of Y. */
  explainedVariance: number;
  /** Leave-one-out error, in the units of Y. */
  cvRmse: number;
  /** Sample standard deviation of Y. */
  stdY: number;
  /** Smallest part of a polynomial term that the terms before it do not explain. */
  pivotShare: number;
  /** How far an ST moves when the ridge of the fit doubles. */
  ridgeSensitivity: number;
}

/** How well the curves and surfaces of HDMR match one output slice, on the rows that they were fitted to. */
export interface RowFit {
  /** 1 minus the mean squared error over the variance of Y. */
  explainedVariance: number;
  /** The error, in the units of Y. */
  rmse: number;
  stdY: number;
}

/** How well VKOGA predicts one output slice on rows that it has not seen, in 10 parts. */
export interface HeldOutFit {
  /** In the units of Y. */
  cvRmse: number;
  stdY: number;
  /** How narrow the bumps of the surface are, with the inputs from 0 to 1. */
  gamma: number;
  /** How much the surface is smoothed. */
  ridge: number;
}

export interface ResultColumn {
  key: string;
  label: string;
  values: Float64Array;
  /** The confidence interval, when it is computed. NaN where an input has none. */
  low?: Float64Array;
  high?: Float64Array;
}

/** One (output, time) slice of a result — the indices for that output column. */
export interface ResultSlice {
  output: string;
  time: number;
  columns: ResultColumn[];
  /** The fit for this slice (PCE, Shapley, HDMR and VKOGA results only). */
  fit?: FitQuality | RowFit | HeldOutFit;
}

export interface FailedOutput {
  /** The label of the output (`yColumnLabel`). */
  output: string;
  reason: string;
}

export interface AnalysisResult {
  method: string;
  parameters: string[];
  slices: ResultSlice[];
  notes: string[];
  /** The settings the analysis ran with (seed, order, base_n, ...) for repro. */
  settings: AnalysisSettings;
  /** Outputs whose calculation failed. They have no slice. */
  failed?: FailedOutput[];
  /** Problems with the result the reader should see (poor fit, low N, ...). */
  warnings?: string[];
}

/** A result with the engine that made it and the time it took, without the start of the worker. */
export interface TimedResult extends AnalysisResult {
  engine: string;
  milliseconds: number;
  /** How the intervals were made, and for how many outputs. */
  intervals?: IntervalRun & { outputs: number };
}

/** One index per input for several outputs together, or for all times of one. */
export interface JointResult {
  columns: ResultColumn[];
  /** The transport problems behind the indices, and those that stopped before the tolerance. */
  solves: number;
  unsolved: number;
  milliseconds: number;
}

/** The intervals of a `JointResult`, by the key of its columns. */
export interface JointIntervals {
  conf: Partial<Record<string, { low: Float64Array; high: Float64Array }>>;
  resamples: number;
  droppedDraws: number;
  solves: number;
  unsolved: number;
  milliseconds: number;
}

export interface IntervalRun {
  level: number;
  resamples: number;
  seed: number;
  milliseconds: number;
  /** Draws that gave no number and were left out. */
  droppedDraws: number;
  /** Fits whose design was near singular, or whose indices depend on the ridge. PCE and Shapley only. */
  weakDraws: number;
}

/** The intervals of some outputs, by the key of the index. They come after the result itself. */
export interface TimedIntervals extends IntervalRun {
  slices: { output: string; time: number; conf: Partial<Record<string, { low: Float64Array; high: Float64Array }>> }[];
  /** Outputs whose intervals failed. */
  failed: FailedOutput[];
}

export type AnalysisSettings = Record<string, string | number | boolean | null>;
