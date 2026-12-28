/** The Rust engine: compiled kernels in one WebAssembly file. It runs in the analysis worker. */

import {
  analyzeBorgonovo, analyzeEfast, analyzeHdmrOutputs, analyzeHsic, analyzeJointTransport, analyzeKucherenko, analyzeMorris, analyzeOptimalTransport, analyzePawn, analyzePceOutputs, analyzeRank, analyzeSobol, analyzeVkoga, initRust,
} from "../../../engines/rust/web/src/index";
import url from "../../../engines/rust/web/wasm/jaxgsa_rust.wasm?url";
import type { Kernels } from "./kernels";

/** Only the intervals of a call that asked for them. */
function drawn<Conf>({ conf, droppedDraws = 0 }: { conf?: Conf; droppedDraws?: number }) {
  if (!conf) throw new Error("the engine gave no intervals");

  return { conf, droppedDraws };
}

export const rustKernels: Kernels = {
  sobol: (design, y) => analyzeSobol(y, design.nParams, { expandedToUnique: design.expandedToUnique }),
  morris: (design, y) => analyzeMorris(design, y),
  efast: analyzeEfast,
  kucherenko: (_, y, nParams) => analyzeKucherenko(y, nParams),
  surrogate: (problem, x, ys, order) => analyzePceOutputs(problem, x, ys, { order }),
  hdmr: (problem, x, ys) => analyzeHdmrOutputs(problem, x, ys),
  borgonovo: analyzeBorgonovo,
  pawn: analyzePawn,
  optimalTransport: analyzeOptimalTransport,
  rank: analyzeRank,
  vkoga: (problem, x, y) => analyzeVkoga(problem, x, y),
  hsic: (problem, x, y) => analyzeHsic(problem, x, y),
  jointTransport: analyzeJointTransport,
  intervals: {
    sobol: (design, y, bootstrap) => drawn(analyzeSobol(y, design.nParams, { expandedToUnique: design.expandedToUnique, bootstrap })),
    morris: (design, y, bootstrap) => drawn(analyzeMorris(design, y, { bootstrap })),
    kucherenko: (y, nParams, bootstrap) => drawn(analyzeKucherenko(y, nParams, { bootstrap })),
    surrogate: (problem, x, ys, order, bootstrap) => analyzePceOutputs(problem, x, ys, { order, bootstrap }).map((fit) => ({ ...drawn(fit), weakDraws: fit.weakDraws ?? 0 })),
    hdmr: (problem, x, ys, bootstrap) => analyzeHdmrOutputs(problem, x, ys, { bootstrap }).map(drawn),
    borgonovo: (problem, x, y, bootstrap) => drawn(analyzeBorgonovo(problem, x, y, { bootstrap })),
    pawn: (problem, x, y, bootstrap) => drawn(analyzePawn(problem, x, y, { bootstrap })),
    optimalTransport: (problem, x, y, bootstrap) => drawn(analyzeOptimalTransport(problem, x, y, { bootstrap })),
    rank: (problem, x, y, bootstrap) => drawn(analyzeRank(problem, x, y, { bootstrap })),
    vkoga: (problem, x, y, bootstrap) => drawn(analyzeVkoga(problem, x, y, { bootstrap })),
    jointTransport: (problem, x, ys, bootstrap) => {
      const found = analyzeJointTransport(problem, x, ys, { bootstrap });

      return { ...drawn(found), solves: found.solves, unsolved: found.unsolved };
    },
  },
};

export async function loadRust(): Promise<Kernels> {
  await initRust(url);

  return rustKernels;
}
