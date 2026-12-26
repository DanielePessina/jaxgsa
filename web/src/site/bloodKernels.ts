/** The Blood engine: compiled kernels in one WebAssembly file. It runs in the analysis worker. */

import {
  analyzeBorgonovo, analyzeEfast, analyzeKucherenko, analyzeMorris, analyzePawn, analyzePceOutputs, analyzeSobol, initBlood,
} from "../../../engines/blood/web/src/index";
import url from "../../../engines/blood/web/wasm/jaxgsa_blood.wasm?url";
import { EngineStartError } from "./engineStart";
import type { Kernels } from "./kernels";

/** Only the intervals of a call that asked for them. */
function drawn<Conf>({ conf, droppedDraws = 0 }: { conf?: Conf; droppedDraws?: number }) {
  if (!conf) throw new Error("the engine gave no intervals");

  return { conf, droppedDraws };
}

export const bloodKernels: Kernels = {
  sobol: (design, y) => analyzeSobol(y, design.nParams, { expandedToUnique: design.expandedToUnique }),
  morris: (design, y) => analyzeMorris(design, y),
  efast: analyzeEfast,
  kucherenko: (_, y, nParams) => analyzeKucherenko(y, nParams),
  surrogate: (problem, x, ys, order) => analyzePceOutputs(problem, x, ys, { order }),
  borgonovo: analyzeBorgonovo,
  pawn: analyzePawn,
  intervals: {
    sobol: (design, y, bootstrap) => drawn(analyzeSobol(y, design.nParams, { expandedToUnique: design.expandedToUnique, bootstrap })),
    morris: (design, y, bootstrap) => drawn(analyzeMorris(design, y, { bootstrap })),
    kucherenko: (y, nParams, bootstrap) => drawn(analyzeKucherenko(y, nParams, { bootstrap })),
    surrogate: (problem, x, ys, order, bootstrap) => analyzePceOutputs(problem, x, ys, { order, bootstrap }).map((fit) => ({ ...drawn(fit), weakDraws: fit.weakDraws ?? 0 })),
    borgonovo: (problem, x, y, bootstrap) => drawn(analyzeBorgonovo(problem, x, y, { bootstrap })),
    pawn: (problem, x, y, bootstrap) => drawn(analyzePawn(problem, x, y, { bootstrap })),
  },
};

export async function loadBlood(): Promise<Kernels> {
  try {
    await initBlood(url);
  } catch (err) {
    throw new EngineStartError("blood", err instanceof Error ? err.message : String(err), Boolean(globalThis.WebAssembly));
  }

  return bloodKernels;
}
