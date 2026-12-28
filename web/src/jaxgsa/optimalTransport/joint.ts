/**
 * Optimal transport port (several outputs): every row is one point, with one
 * coordinate per output, and the index says how far the whole cloud of points
 * moves when an input is known.
 *
 * Port of the modes `"multivariate"` (all outputs) and `"trajectory"` (the times
 * of one output) in `src/jaxgsa/optimal_transport/_analyze.py`. There is no
 * closed form here, so every class needs a solver. It finds the plan with a small
 * entropy term, like `_solver.py`: a few plain updates, then damped Newton steps.
 * The steps are not the same as in Python, but the solution is.
 */

import { bootstrap, type BootstrapOptions, type Intervals } from "../bootstrap";
import { extent, powerOfTwoScale, varianceState } from "../moments";
import type { ProblemSpec } from "../sampling";
import { classesOf, stillIndices, type OptimalTransportIndices } from "./analyze";

/** The defaults of Python. The entropy term is relative to twice the total variance. */
const EPSILON = 0.03;

const MAX_ITER = 2000;

const TOL = 1e-9;

/** Plain updates before the first Newton step. */
const WARM_UP = 10;

/** Damping of a Newton step: the smallest value above 0, the factor between two values, and the end. */
const DAMPING = { least: 1e-3, step: 8, most: 1e8 };

export interface SolveCount {
  solves: number;
  /** Solves that stopped before they reached the tolerance. */
  unsolved: number;
}

type Parts = "ot" | "advective" | "diffusive" | "S1";

/** Solves `a x = b` in place of `b`, for a symmetric (p, p) matrix with a filled lower triangle. False if it is not positive definite. */
function solveSymmetric(a: Float64Array, p: number, b: Float64Array): boolean {
  for (let i = 0; i < p; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i * p + j];

      for (let k = 0; k < j; k++) sum -= a[i * p + k] * a[j * p + k];

      if (i === j) {
        if (!(sum > 0)) return false;
        a[i * p + i] = Math.sqrt(sum);
      } else a[i * p + j] = sum / a[j * p + j];
    }
  }

  for (let i = 0; i < p; i++) {
    for (let k = 0; k < i; k++) b[i] -= a[i * p + k] * b[k];
    b[i] /= a[i * p + i];
  }

  for (let i = p - 1; i >= 0; i--) {
    b[i] /= a[i * p + i];

    for (let k = 0; k < i; k++) b[k] -= a[i * p + k] * b[i];
  }

  return true;
}

/**
 * The cost of the plan that moves `n` points onto `p` class members, all with equal weights.
 * `kernel`, (n, p), is minus the squared distances over the entropy term, and so is the cost.
 *
 * With `g` fixed, the best weights of the points follow. So the solver only has to raise the dual,
 * a concave function of the `p` numbers `g`, until every member receives its share.
 */
function solve(kernel: Float64Array, n: number, p: number) {
  /** The plan of `g`: every row of `plan` sums to 1. `got` is what each member receives. */
  const planOf = (g: Float64Array, plan: Float64Array) => {
    const got = new Float64Array(p);
    let dual = 0;

    for (let i = 0; i < n; i++) {
      let top = -Infinity;

      for (let j = 0; j < p; j++) top = Math.max(top, kernel[i * p + j] + g[j]);
      let total = 0;

      for (let j = 0; j < p; j++) total += plan[i * p + j] = Math.exp(kernel[i * p + j] + g[j] - top);

      for (let j = 0; j < p; j++) got[j] += (plan[i * p + j] /= total) / n;
      dual -= (top + Math.log(total)) / n;
    }

    let error = 0;

    for (let j = 0; j < p; j++) {
      dual += g[j] / p;
      error += Math.abs(got[j] - 1 / p);
    }

    return { g, plan, got, dual, error };
  };

  let now = planOf(new Float64Array(p), new Float64Array(n * p));
  let spare: Float64Array = new Float64Array(n * p);
  let damping = 0;
  const hessian = new Float64Array(p * p);
  const damped = new Float64Array(p * p);
  let count = 1;

  const move = (g: Float64Array) => {
    const next = planOf(g, spare);
    count++;

    return next;
  };

  const take = (next: typeof now) => {
    spare = now.plan;
    now = next;
  };

  while (count <= WARM_UP && now.error > TOL) take(move(now.g.map((v, j) => v - Math.log(Math.max(p * now.got[j], 1e-300)))));

  while (now.error > TOL && count < MAX_ITER && damping < DAMPING.most) {
    // A constant added to g changes nothing. The first term makes that direction regular.
    hessian.fill(1 / (p * p));

    for (let i = 0; i < n; i++) {
      for (let j = 0; j < p; j++) {
        const own = now.plan[i * p + j] / n;

        // Below rounding.
        if (own < 1e-24) continue;

        for (let k = 0; k <= j; k++) hessian[j * p + k] -= own * now.plan[i * p + k];
      }
    }

    for (let j = 0; j < p; j++) hessian[j * p + j] += now.got[j];

    for (let better = false; !better && count < MAX_ITER && damping < DAMPING.most; ) {
      damped.set(hessian);

      for (let j = 0; j < p; j++) damped[j * p + j] += damping / p;
      const slope = now.got.map((v) => 1 / p - v);
      const step = slope.slice();

      if (solveSymmetric(damped, p, step)) {
        const next = move(now.g.map((v, j) => v + step[j]));
        const rise = slope.reduce((sum, v, j) => sum + v * step[j], 0);
        // Close to the solution the rise drowns in rounding, and the error decides.
        better = next.dual > now.dual + 1e-3 * rise || (now.error < 1e-3 && next.error < 0.5 * now.error);

        if (better) take(next);
      }

      damping = better ? (damping > DAMPING.least ? damping / DAMPING.step : 0) : Math.max(DAMPING.least, damping * DAMPING.step);
    }
  }

  let cost = 0;

  for (let i = 0; i < kernel.length; i++) cost -= (now.plan[i] * kernel[i]) / n;

  return { cost, solved: now.error <= TOL };
}

/** The points of all rows, one array per output that is not constant, each with mean 0 and standard deviation 1. */
function pointsOf(ys: Float64Array[]): Float64Array[] {
  return ys.flatMap((y) => {
    if (varianceState(y)) return [];
    const scale = powerOfTwoScale(...extent(y));
    const mean = y.reduce((sum, v) => sum + (v * scale) / y.length, 0);
    const width = Math.sqrt(y.reduce((sum, v) => sum + (v * scale - mean) ** 2, 0) / y.length);

    return [y.map((v) => (v * scale - mean) / width)];
  });
}

/** Prepares the table once, and returns the function that gives the indices of any `n` of its rows. */
function jointOf(problem: ProblemSpec, x: Float64Array, ys: Float64Array[], count: SolveCount): (rows: Int32Array) => OptimalTransportIndices {
  if (ys.length === 0) throw new Error("optimal transport: at least one output is required");
  const n = ys[0].length;

  if (ys.some((y) => y.length !== n)) throw new Error("optimal transport: the outputs have different numbers of rows");
  const D = problem.names.length;
  const { classes, starts, sizes, order } = classesOf(problem, x, n);
  const points = pointsOf(ys);

  return (rows) => {
    const out = stillIndices(D);
    const cloud = points.map((z) => Float64Array.from(rows, (row) => z[row]));
    const means = cloud.map((z) => z.reduce((sum, v) => sum + v, 0) / n);
    const spread = cloud.reduce((sum, z, e) => sum + (z.every((v) => v === z[0]) ? 0 : (2 * z.reduce((s, v) => s + (v - means[e]) ** 2, 0)) / (n - 1)), 0);

    if (spread === 0) return out;

    for (let d = 0; d < D; d++) {
      const drawn = order(rows, d);

      for (let c = 0; c < classes; c++) {
        const p = sizes[c];
        const kernel = new Float64Array(n * p);
        let shift = 0;

        for (const [e, z] of cloud.entries()) {
          const own = Float64Array.from(drawn.subarray(starts[c], starts[c + 1]), (row) => points[e][row]);
          shift += (own.reduce((sum, v) => sum + v, 0) / p - means[e]) ** 2;

          for (let i = 0; i < n; i++) for (let j = 0; j < p; j++) kernel[i * p + j] -= (z[i] - own[j]) ** 2 / (spread * EPSILON);
        }

        const { cost, solved } = solve(kernel, n, p);
        const weight = p / n;
        count.solves++;

        if (!solved) count.unsolved++;
        out.ot[d] += weight * cost * EPSILON;
        out.advective[d] += (weight * shift) / spread;
        out.diffusive[d] += weight * Math.max(cost * EPSILON - shift / spread, 0);
      }

      // S1 divides by the variance with n and not n - 1.
      out.S1[d] = ((2 * n) / (n - 1)) * out.advective[d];
    }

    return out;
  };
}

/** The indices of all `ys` together. `x` is (N, D) row by row. */
export function analyzeJointTransport(problem: ProblemSpec, x: Float64Array, ys: Float64Array[]): OptimalTransportIndices & SolveCount {
  const count = { solves: 0, unsolved: 0 };
  const indices = jointOf(problem, x, ys, count)(Int32Array.from({ length: ys[0]?.length ?? 0 }, (_, i) => i));

  return { ...indices, ...count };
}

/** Intervals of the same indices, by the rules of `bootstrapOptimalTransport`. */
export function bootstrapJointTransport(problem: ProblemSpec, x: Float64Array, ys: Float64Array[], options: BootstrapOptions): Intervals<Parts> & SolveCount {
  const count = { solves: 0, unsolved: 0 };
  const indices = jointOf(problem, x, ys, count);
  const n = ys[0].length;
  const point = indices(Int32Array.from({ length: n }, (_, i) => i));

  const found = bootstrap(["ot", "advective", "diffusive", "S1"], n, problem.names.length, options, (rows) => {
    // Equal points say nothing about the inputs. Python uses the point estimate for such a draw.
    return ys.every((y) => rows.every((row) => y[row] === y[rows[0]])) ? point : indices(rows);
  }, point);

  return { ...found, ...count };
}
