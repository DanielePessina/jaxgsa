/** HDMR of every output of one table: the estimate, and its intervals from resampled rows. */

import { bootstrap, countRows, type BootstrapOptions, type Intervals } from "@/jaxgsa/bootstrap";
import { findDependentInput } from "@/jaxgsa/pce/dependence";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { hdmrFitter, type HdmrIndices } from "./fit";

/** The largest term has 25 coefficients, and 5 with a single input. The fit needs one row more. */
export const leastRows = (inputs: number) => (inputs > 1 ? 26 : 6);

function prepare(problem: ProblemSpec, x: Float64Array, ys: Float64Array[]) {
  const n = x.length / problem.names.length;

  if (ys.some((y) => y.length !== n)) throw new Error(`hdmr: x has ${n} rows but an output has another number of values`);

  if (n < leastRows(problem.names.length)) throw new Error(`hdmr: at least ${leastRows(problem.names.length)} rows are required, got ${n}`);
  const dependent = findDependentInput(x, problem.names);

  if (dependent) throw new Error(`hdmr: ${dependent.name} ${dependent.from.length === 0 ? "has the same value in every row" : `follows from ${dependent.from.join(", ")}`}`);
  const fit = hdmrFitter(problem, x, ys);

  return { n, fit, estimate: fit(new Float64Array(n).fill(1)) };
}

/** `ys` holds one array per output. The answer has the same order. */
export const analyzeHdmr = (problem: ProblemSpec, x: Float64Array, ys: Float64Array[]): HdmrIndices[] => prepare(problem, x, ys).estimate;

/** Every resample is a new fit. Resampling raises the indices, so the draws move until their mean is the estimate, as in Python. */
export function bootstrapHdmr(problem: ProblemSpec, x: Float64Array, ys: Float64Array[], options: BootstrapOptions): Intervals<"S1" | "ST">[] {
  const { n, fit, estimate } = prepare(problem, x, ys);
  const named = (found: HdmrIndices[]) => Object.fromEntries(found.flatMap(({ S1, ST }, q) => [[`S1 ${q}`, S1], [`ST ${q}`, ST]]));
  const { conf, dropped } = bootstrap(ys.flatMap((_, q) => [`S1 ${q}`, `ST ${q}`]), n, problem.names.length, options, (rows) => named(fit(countRows(rows, n))), named(estimate));

  return ys.map((_, q) => ({
    conf: { S1: conf[`S1 ${q}`], ST: conf[`ST ${q}`] },
    droppedDraws: dropped[`S1 ${q}`] + dropped[`ST ${q}`],
  }));
}
