/**
 * The jax-js engine. It runs in the analysis worker.
 *
 * Ownership rule: every port call consumes its input
 * arrays. The analyze ports build their own device copies from the host
 * arrays they receive, and `analyzeKucherenko` consumes the `np.Array` objects
 * built here. So each call makes fresh arrays and never reuses a device buffer.
 */

import { defaultDevice, init, numpy as np } from "@jax-js/jax";
import { analyzeBorgonovo } from "@/jaxgsa/borgonovo/analyze";
import { bootstrapBorgonovo } from "@/jaxgsa/borgonovo/bootstrap";
import { analyzeEfast } from "@/jaxgsa/efast/analyze";
import { analyzeHdmr, bootstrapHdmr } from "@/jaxgsa/hdmr/analyze";
import { analyzeHsic } from "@/jaxgsa/hsic/analyze";
import { analyzeKucherenko } from "@/jaxgsa/kucherenko";
import { bootstrapKucherenko } from "@/jaxgsa/kucherenko/bootstrap";
import { analyzeMorris } from "@/jaxgsa/morris/analyze";
import { bootstrapMorris } from "@/jaxgsa/morris/bootstrap";
import { analyzeOptimalTransport } from "@/jaxgsa/optimalTransport/analyze";
import { bootstrapOptimalTransport } from "@/jaxgsa/optimalTransport/bootstrap";
import { analyzeJointTransport, bootstrapJointTransport } from "@/jaxgsa/optimalTransport/joint";
import { analyzePawn } from "@/jaxgsa/pawn/analyze";
import { bootstrapPawn } from "@/jaxgsa/pawn/bootstrap";
import { bootstrapSurrogate } from "@/jaxgsa/pce/bootstrap";
import { analyzeRank } from "@/jaxgsa/rank/analyze";
import { bootstrapRank } from "@/jaxgsa/rank/bootstrap";
import { analyzeShapleyPce } from "@/jaxgsa/shapley/analyze";
import { analyzeSobol } from "@/jaxgsa/sobol/analyze";
import { bootstrapSobol } from "@/jaxgsa/sobol/bootstrap";
import { analyzeVkoga, bootstrapVkoga } from "@/jaxgsa/vkoga/analyze";
import type { Kernels } from "./kernels";

let started: Promise<void> | null = null;

/**
 * Start the jax-js runtime once, on the `wasm` device. It computes in float64,
 * which the comparison with Python needs. WebGPU has float32 only, so the
 * graphics card is never asked for.
 */
export function initJax(): Promise<void> {
  started ??= init("wasm")
    .then(() => {
      defaultDevice("wasm");
    })
    .catch((err) => {
      started = null;
      throw err;
    });

  return started;
}

/**
 * The outputs, small enough that their squares fit a float64, and the scale
 * that did it. The scale is 1 for ordinary values. It is the rule of
 * `overflow_scale` in the Python package. A power of 2 changes no digit.
 */
function limited(y: Float64Array): [Float64Array, number] {
  if (!y.some((v) => Number.isFinite(v) && Math.abs(v) > 2 ** 384)) return [y, 1];
  const scale = 2 ** -640;

  return [y.map((v) => v * scale), scale];
}

const small = (y: Float64Array) => limited(y)[0];

export const jaxKernels: Kernels = {
  sobol: (design, y) => analyzeSobol(small(y), design.nParams, { expandedToUnique: design.expandedToUnique }),
  morris: (design, y) => analyzeMorris(design, y),
  efast: (design, y) => analyzeEfast(design, small(y)),
  kucherenko: (samples, y, nParams) => {
    // The variance of the port has the squared unit of the scaled output, so it stays here.
    const n = y.length / (2 * nParams + 1);
    const constantJoint = Number.isInteger(n) && n > 0 && y.subarray(0, n).every((v) => v === y[0]);

    // SAFETY: the samples and the outputs are host arrays, never shared memory.
    const { S1, ST } = analyzeKucherenko(
      np.array(samples as Float64Array<ArrayBuffer>, { dtype: np.float64 }).reshape([samples.length / nParams, nParams]),
      np.array(small(y) as Float64Array<ArrayBuffer>, { dtype: np.float64 }),
      constantJoint,
    );

    return { S1, ST };
  },
  surrogate: (problem, x, ys, order) =>
    ys.map((y) => {
      const [values, scale] = limited(y);
      const fit = analyzeShapleyPce(problem, x, values, { order, diagnostics: true });

      return { ...fit, diagnostics: fit.diagnostics && { ...fit.diagnostics, cvRmse: fit.diagnostics.cvRmse / scale, stdY: fit.diagnostics.stdY / scale } };
    }),
  hdmr: analyzeHdmr,
  borgonovo: (problem, x, y) => analyzeBorgonovo(problem, x, y),
  pawn: analyzePawn,
  optimalTransport: analyzeOptimalTransport,
  rank: (problem, x, y) => analyzeRank(problem, x, small(y)),
  vkoga: analyzeVkoga,
  hsic: (problem, x, y) => analyzeHsic(problem, x, y),
  jointTransport: analyzeJointTransport,
  intervals: {
    sobol: (design, y, options) => bootstrapSobol(small(y), design.nParams, design.expandedToUnique, options),
    morris: (design, y, options) => bootstrapMorris(design, y, options),
    kucherenko: (y, nParams, options) => bootstrapKucherenko(small(y), nParams, options),
    surrogate: (problem, x, ys, order, options) => bootstrapSurrogate(problem, x, ys.map(small), order, options),
    hdmr: bootstrapHdmr,
    borgonovo: (problem, x, y, options) => bootstrapBorgonovo(problem, x, y, options),
    pawn: bootstrapPawn,
    optimalTransport: bootstrapOptimalTransport,
    rank: (problem, x, y, options) => bootstrapRank(problem, x, small(y), options),
    vkoga: bootstrapVkoga,
    jointTransport: bootstrapJointTransport,
  },
};

export async function loadJax(): Promise<Kernels> {
  await initJax();

  return jaxKernels;
}
