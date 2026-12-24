/** The Blood engine: compiled kernels in one WebAssembly file. It runs in the analysis worker. */

import {
  analyzeBorgonovo, analyzeEfast, analyzeKucherenko, analyzeMorris, analyzePawn, analyzePceOutputs, analyzeSobol, initBlood,
} from "../../../engines/blood/web/src/index";
import url from "../../../engines/blood/web/wasm/jaxgsa_blood.wasm?url";
import type { Kernels } from "./kernels";

export const bloodKernels: Kernels = {
  sobol: (design, y) => analyzeSobol(y, design.nParams, { expandedToUnique: design.expandedToUnique }),
  morris: analyzeMorris,
  efast: analyzeEfast,
  kucherenko: (_, y, nParams) => analyzeKucherenko(y, nParams),
  surrogate: (problem, x, ys, order) => analyzePceOutputs(problem, x, ys, { order }),
  borgonovo: analyzeBorgonovo,
  pawn: analyzePawn,
};

export async function loadBlood(): Promise<Kernels> {
  await initBlood(url);

  return bloodKernels;
}
