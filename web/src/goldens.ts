/** What the specs share: the answers of the Python package, and the comparison with them. */

import { readFileSync } from "node:fs";
import { demoById } from "@/site/demos";
import rawBorgonovo from "../../goldens/v1.1.0/borgonovo.json";
import rawEfast from "../../goldens/v1.1.0/efast.json";
import rawKucherenko from "../../goldens/v1.1.0/kucherenko.json";
import rawMorris from "../../goldens/v1.1.0/morris.json";
import rawPawn from "../../goldens/v1.1.0/pawn.json";
import rawPce from "../../goldens/v1.1.0/pce.json";
import rawShapley from "../../goldens/v1.1.0/shapley.json";
import rawSobol from "../../goldens/v1.1.0/sobol.json";

interface Tolerance {
  rtol: number;
  atol: number;
}

/** One file of goldens/generate.py. The inputs are those of `ISHIGAMI`. */
interface Golden<Expected> {
  x: number[][];
  y: number[];
  expected: Expected;
  tolerance: Tolerance;
}

interface Shares {
  S1: number[];
  ST: number[];
}

interface MorrisDesignJson {
  n_expanded: number;
  n_trajectories: number;
  n_levels: number;
  expanded_to_unique: number[];
  ee_idx_after: number[][];
  ee_idx_before: number[][];
  ee_delta: number[][];
}

// SAFETY: goldens/generate.py writes this file with this schema.
export const KUCHERENKO = rawKucherenko as Golden<Shares & { variance: number }>;

// SAFETY: goldens/generate.py writes this file with this schema.
export const SOBOL = rawSobol as Golden<Shares> & { config: { base_n: number; calc_second_order: boolean } };

// SAFETY: goldens/generate.py writes this file with this schema.
export const MORRIS = rawMorris as Golden<{ mu: number[]; mu_star: number[]; sigma: number[] }> & { design: MorrisDesignJson };

// SAFETY: goldens/generate.py writes this file with this schema.
export const PCE = rawPce as Golden<Shares> & { config: { order: number; ridge: number } };

// SAFETY: goldens/generate.py writes this file with this schema.
export const SHAPLEY = rawShapley as Golden<Shares & { Sh: number[] }> & { config: { backend: string; order: number } };

// SAFETY: goldens/generate.py writes this file with this schema.
export const BORGONOVO = rawBorgonovo as Golden<{ delta: number[]; S1: number[] }>;

// SAFETY: goldens/generate.py writes this file with this schema.
export const PAWN = rawPawn as Golden<{ pawn: number[] }>;

// SAFETY: goldens/generate.py writes this file with this schema.
export const EFAST = rawEfast as Golden<Shares> & { config: { n_per_curve: number; M: number } };

interface SharedProblems {
  inputs: { given_range: { x: number[][]; ys: { base: number[] } } };
  cases: { shapley: { id: string; order?: number; expected: { values?: Record<string, number[]> }[] }[] };
}

// SAFETY: web/scripts/shared_problems.py writes this file with this schema.
const shared = JSON.parse(readFileSync(new URL("./site/shared-problems.golden.json", import.meta.url), "utf8")) as SharedProblems;

/** Values that fill 30% of each range, where a wrong rule for the ridge shows. */
export const RANGE = {
  x: shared.inputs.given_range.x,
  y: shared.inputs.given_range.ys.base,
  cases: shared.cases.shapley
    .filter((c) => c.id.startsWith("range-"))
    .map((c) => ({
      order: c.order!,
      S1: (c.expected[0].values?.S1 ?? []).map(Number),
      ST: (c.expected[0].values?.ST ?? []).map(Number),
      Sh: (c.expected[0].values?.Sh ?? []).map(Number),
    })),
};

/** The problem of the fixtures: three uniform inputs from -pi to pi. */
export const ISHIGAMI = demoById("ishigami");

/** The same length, and every number within the tolerance, as `numpy.allclose`. */
export function allclose(actual: Float64Array, expected: ArrayLike<number>, { atol, rtol }: Tolerance): boolean {
  return actual.length === expected.length && actual.every((v, i) => Math.abs(v - expected[i]) <= atol + rtol * Math.abs(expected[i]));
}
