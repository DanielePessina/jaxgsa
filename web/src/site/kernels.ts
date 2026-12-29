/**
 * What an engine must compute. `engine.ts` calls it and builds the results, so
 * every engine gets the same checks, warnings and labels. Each function takes
 * host arrays and leaves them as they are.
 */

import type { BootstrapOptions, Intervals } from "@/jaxgsa/bootstrap";
import type { EfastDesign } from "@/jaxgsa/efast/sample";
import type { MorrisDesign } from "@/jaxgsa/morris/sample";
import type { HdmrIndices } from "@/jaxgsa/hdmr/fit";
import type { HsicIndices } from "@/jaxgsa/hsic/analyze";
import type { SurrogateIntervals } from "@/jaxgsa/pce/bootstrap";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import type { OptimalTransportIndices } from "@/jaxgsa/optimalTransport/analyze";
import type { SolveCount } from "@/jaxgsa/optimalTransport/joint";
import type { SobolDesign } from "@/jaxgsa/sobol/sample";
import type { VkogaDiagnostics } from "@/jaxgsa/vkoga/analyze";
import type { FitQuality } from "./model";

export interface Shares {
  S1: Float64Array;
  ST: Float64Array;
}

export interface SurrogateFit extends Shares {
  Sh: Float64Array;
  /** The order that was fitted. It can be lower than the one asked for. */
  order: number;
  diagnostics?: FitQuality;
}

export interface Kernels {
  sobol: (design: SobolDesign, y: Float64Array) => Shares;
  morris: (design: MorrisDesign, y: Float64Array) => { mu: Float64Array; mu_star: Float64Array; sigma: Float64Array };
  efast: (design: EfastDesign, y: Float64Array) => Shares;
  kucherenko: (samples: Float64Array, y: Float64Array, nParams: number) => Shares;
  /** One polynomial per output. It gives PCE and Shapley. */
  surrogate: (problem: ProblemSpec, x: Float64Array, ys: Float64Array[], order: number) => SurrogateFit[];
  /** One fit per output. */
  hdmr: (problem: ProblemSpec, x: Float64Array, ys: Float64Array[]) => HdmrIndices[];
  borgonovo: (problem: ProblemSpec, x: Float64Array, y: Float64Array) => { delta: Float64Array; S1: Float64Array };
  pawn: (problem: ProblemSpec, x: Float64Array, y: Float64Array) => { pawn: Float64Array };
  optimalTransport: (problem: ProblemSpec, x: Float64Array, y: Float64Array) => OptimalTransportIndices;
  rank: (problem: ProblemSpec, x: Float64Array, y: Float64Array) => { S1: Float64Array };
  vkoga: (problem: ProblemSpec, x: Float64Array, y: Float64Array) => Shares & { diagnostics: VkogaDiagnostics };
  hsic: (problem: ProblemSpec, x: Float64Array, y: Float64Array) => HsicIndices;
  /** All `ys` together: one index per input. */
  jointTransport: (problem: ProblemSpec, x: Float64Array, ys: Float64Array[]) => OptimalTransportIndices & SolveCount;
  intervals: IntervalKernels;
}

/** Bootstrap intervals of the same indices. eFAST has none, because there is nothing to resample. HSIC has a permutation test in their place. */
export interface IntervalKernels {
  sobol: (design: SobolDesign, y: Float64Array, options: BootstrapOptions) => Intervals<"S1" | "ST">;
  morris: (design: MorrisDesign, y: Float64Array, options: BootstrapOptions) => Intervals<"mu" | "mu_star" | "sigma">;
  kucherenko: (y: Float64Array, nParams: number, options: BootstrapOptions) => Intervals<"S1" | "ST">;
  /** All outputs share the resamples and most of the work. */
  surrogate: (problem: ProblemSpec, x: Float64Array, ys: Float64Array[], order: number, options: BootstrapOptions) => SurrogateIntervals[];
  hdmr: (problem: ProblemSpec, x: Float64Array, ys: Float64Array[], options: BootstrapOptions) => Intervals<"S1" | "ST">[];
  borgonovo: (problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions) => Intervals<"delta" | "S1">;
  pawn: (problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions) => Intervals<"pawn">;
  optimalTransport: (problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions) => Intervals<"ot" | "advective" | "diffusive" | "S1">;
  rank: (problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions) => Intervals<"S1">;
  vkoga: (problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions) => Intervals<"S1" | "ST">;
  jointTransport: (problem: ProblemSpec, x: Float64Array, ys: Float64Array[], options: BootstrapOptions) => Intervals<"ot" | "advective" | "diffusive" | "S1"> & SolveCount;
}
