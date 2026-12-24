/**
 * The jax-js engine. It runs in the analysis worker.
 *
 * Ownership rule (see web/docs/PLAN-WASM.md): every port call consumes its input
 * arrays. The analyze ports build their own device copies from the host
 * arrays they receive, and `analyzeKucherenko` consumes the `np.Array` objects
 * built here. So each call makes fresh arrays and never reuses a device buffer.
 */

import { defaultDevice, init, numpy as np } from "@jax-js/jax";
import { analyzeBorgonovo } from "@/jaxgsa/borgonovo/analyze";
import { bootstrapBorgonovo } from "@/jaxgsa/borgonovo/bootstrap";
import { analyzeEfast } from "@/jaxgsa/efast/analyze";
import { analyzeKucherenko } from "@/jaxgsa/kucherenko";
import { bootstrapKucherenko } from "@/jaxgsa/kucherenko/bootstrap";
import { analyzeMorris } from "@/jaxgsa/morris/analyze";
import { bootstrapMorris } from "@/jaxgsa/morris/bootstrap";
import { analyzePawn } from "@/jaxgsa/pawn/analyze";
import { bootstrapPawn } from "@/jaxgsa/pawn/bootstrap";
import { bootstrapSurrogate } from "@/jaxgsa/pce/bootstrap";
import { analyzeShapleyPce } from "@/jaxgsa/shapley/analyze";
import { analyzeSobol } from "@/jaxgsa/sobol/analyze";
import { bootstrapSobol } from "@/jaxgsa/sobol/bootstrap";
import type { Kernels } from "./kernels";

let started: Promise<void> | null = null;

/**
 * Start the jax-js runtime once, on the `wasm` device. It computes in float64,
 * which the comparison with Python needs. WebGPU has float32 only, so the
 * graphics card is never asked for.
 */
export function initJax(): Promise<void> {
  started ??= init("wasm").then(() => {
    defaultDevice("wasm");
  });

  return started;
}

export const jaxKernels: Kernels = {
  sobol: (design, y) => analyzeSobol(y, design.nParams, { expandedToUnique: design.expandedToUnique }),
  morris: analyzeMorris,
  efast: analyzeEfast,
  kucherenko: (samples, y, nParams) =>
    // SAFETY: the samples and the outputs are host arrays, never shared memory.
    analyzeKucherenko(
      np.array(samples as Float64Array<ArrayBuffer>, { dtype: np.float64 }).reshape([samples.length / nParams, nParams]),
      np.array(y as Float64Array<ArrayBuffer>, { dtype: np.float64 }),
    ),
  surrogate: (problem, x, ys, order) => ys.map((y) => analyzeShapleyPce(problem, x, y, { order, diagnostics: true })),
  borgonovo: analyzeBorgonovo,
  pawn: analyzePawn,
  intervals: {
    sobol: (design, y, options) => bootstrapSobol(y, design.nParams, design.expandedToUnique, options),
    morris: bootstrapMorris,
    kucherenko: bootstrapKucherenko,
    surrogate: bootstrapSurrogate,
    borgonovo: bootstrapBorgonovo,
    pawn: bootstrapPawn,
  },
};

export async function loadJax(): Promise<Kernels> {
  await initJax();

  return jaxKernels;
}
