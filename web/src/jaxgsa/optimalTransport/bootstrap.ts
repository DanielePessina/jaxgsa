/**
 * Intervals of the transport indices. A resample draws rows and gets classes of
 * its own. The draws of an index are moved so that their mean is the point
 * estimate, as in Python: the resampling adds noise, and it only pushes the
 * index up.
 */

import { bootstrap, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { ProblemSpec } from "../sampling";
import { transportOf } from "./analyze";

export function bootstrapOptimalTransport(problem: ProblemSpec, x: Float64Array, y: Float64Array, options: BootstrapOptions): Intervals<"ot" | "advective" | "diffusive" | "S1"> {
  const indices = transportOf(problem, x, y);
  const point = indices(Int32Array.from(y, (_, i) => i));

  return bootstrap(["ot", "advective", "diffusive", "S1"], y.length, problem.names.length, options, (rows) => {
    // Equal outputs say nothing about the inputs. Python uses the point estimate for such a draw.
    return rows.every((row) => y[row] === y[rows[0]]) ? point : indices(rows);
  }, point);
}
