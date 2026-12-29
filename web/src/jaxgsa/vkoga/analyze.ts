/** VKOGA of one output: the estimate, and its intervals from resampled rows. */

import { kernelSurrogate, FOLDS, type KernelIndices } from "../../../../engines/rust/web/src/kernelSurrogate";
import { unitColumn } from "../../../../engines/rust/web/src/unit";
import { bootstrap, type BootstrapOptions, type Intervals } from "@/jaxgsa/bootstrap";
import { extent, powerOfTwoScale } from "@/jaxgsa/moments";
import { findDependentInput } from "@/jaxgsa/pce/dependence";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { kernelFitter } from "./fit";

export interface VkogaDiagnostics {
  /** The error on rows that the fit has not seen, in the units of the output. */
  cvRmse: number;
  stdY: number;
  /** How narrow the bumps are: a bump is `exp(-gamma |u - centre|^2)`, with the inputs from 0 to 1. */
  gamma: number;
  ridge: number;
}

function prepare(problem: ProblemSpec, x: Float64Array, y: Float64Array) {
  const [n, d] = [y.length, problem.names.length];

  if (x.length !== n * d) throw new Error(`vkoga: x has ${x.length / d} rows but the output has ${n} values`);

  if (d < 2) throw new Error("vkoga: at least 2 inputs are required");

  if (n < FOLDS) throw new Error(`vkoga: at least ${FOLDS} rows are required, got ${n}`);
  const dependent = findDependentInput(x, problem.names);

  if (dependent) throw new Error(`vkoga: ${dependent.name} ${dependent.from.length === 0 ? "has the same value in every row" : `follows from ${dependent.from.join(", ")}`}`);
  const unit = new Float64Array(n * d);

  for (const [k, spec] of problem.marginals.entries()) unit.set(unitColumn(spec, x, d, k), k * n);

  return kernelSurrogate(kernelFitter, unit, y, powerOfTwoScale(...extent(y)));
}

export function analyzeVkoga(problem: ProblemSpec, x: Float64Array, y: Float64Array): KernelIndices & { diagnostics: VkogaDiagnostics } {
  const { indices, ...diagnostics } = prepare(problem, x, y);

  return { ...indices(Int32Array.from(y.keys())), diagnostics };
}

/** Every resample is a new fit, with the kernel width and the ridge of the estimate. */
export function bootstrapVkoga(problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions): Intervals<"S1" | "ST"> {
  const { indices } = prepare(problem, x, y);

  return bootstrap(["S1", "ST"], y.length, problem.names.length, options, (rows) => {
    const { S1, ST } = indices(rows);

    return { S1, ST };
  });
}
