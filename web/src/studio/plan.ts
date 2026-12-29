/**
 * Which methods fit this table. A method runs only when its own needs are met,
 * not when it merely gives a number. Everything here is about correctness; the
 * page shows the reasons and never says which method to prefer.
 */

import { discreteValues } from "@/jaxgsa/borgonovo/analyze";
import { leastRows } from "@/jaxgsa/hdmr/analyze";
import { findDependentInput } from "@/jaxgsa/pce/dependence";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import type { KucherenkoDesign } from "@/jaxgsa/kucherenko/sample";
import type { SobolDesign } from "@/jaxgsa/sobol/sample";
import type { DesignMethod, GeneratedDesign, GivenDataMethod, YColumn } from "@/site/model";
import type { LinkedPair } from "@/tables/study";
import { DESIGN_METHODS, designName, type MethodKey } from "./methodFacts";
import { listText } from "./text";

/** Rows for a calculation: inputs row by row, one array per output, and where each row came from. */
export interface Sample {
  x: Float64Array;
  columns: YColumn[];
  /** Row numbers in the table, or run numbers of the study. */
  ids: number[];
}

/** Below this, the distribution of an output inside one slice of an input is mostly noise. */
const MIN_ROWS_FOR_DISTRIBUTIONS = 100;

/** A Sobol sequence links inputs by chance when it is short. From this many independent rows on, a strong link is in the data. */
const MIN_ROWS_FOR_LINKS = 256;

/** PAWN cuts each input into ten slices, as in Python. */
const PAWN_SLICES = 10;

/** VKOGA holds out a tenth of the rows at a time, as in Python. */
const VKOGA_ROWS = 10;

/**
 * Runs of a design that are independent draws of the inputs. The rest of a
 * Sobol or Kucherenko design repeats values from these runs, so its rows are
 * not a random sample. A random sample is all independent. Morris and eFAST rows follow paths: none are.
 */
export function independentRuns(design: GeneratedDesign): number[] {
  if (design.method === "random") return Array.from({ length: design.nRuns }, (_, i) => i);

  if (design.method === "sobol") {
    // SAFETY: the method discriminator says which port made the design.
    const { expandedToUnique } = design.port as SobolDesign;
    const step = design.nParams + 2;
    const runs = new Set<number>();

    // Each base point holds A, then one mixed row per input, then B.
    for (let i = 0; i < expandedToUnique.length; i += step) {
      runs.add(expandedToUnique[i]);
      runs.add(expandedToUnique[i + step - 1]);
    }

    return [...runs].sort((a, b) => a - b);
  }

  if (design.method === "kucherenko") {
    // SAFETY: the method discriminator says which port made the design.
    const { baseN } = design.port as KucherenkoDesign;

    return Array.from({ length: baseN }, (_, i) => i);
  }

  return [];
}

/** Links that are strong, and too strong to be chance in a table this small. */
export function strongLinks(linked: LinkedPair[], rows: number): LinkedPair[] {
  return linked.filter((l) => Math.abs(l.correlation) >= Math.max(0.3, 3 / Math.sqrt(rows)));
}

const linkText = ({ a, b, correlation }: LinkedPair) => `independent inputs are required, but ${a} and ${b} move together (correlation ${correlation.toFixed(2)})`;

/** The input with too few filled PAWN slices, when the ranges are much wider than the data. */
function emptySlices({ names, marginals }: ProblemSpec, { x }: Sample): string | null {
  const D = names.length;

  for (const [j, m] of marginals.entries()) {
    if (m.kind !== "uniform") continue;
    const counts = Array.from({ length: PAWN_SLICES }, () => 0);

    for (let i = j; i < x.length; i += D) {
      const u = (x[i] - m.low) / (m.high - m.low);

      if (u >= 0 && u <= 1) counts[Math.min(PAWN_SLICES - 1, Math.floor(u * PAWN_SLICES))]++;
    }

    if (counts.filter((n) => n >= 2).length < PAWN_SLICES / 2) return names[j];
  }

  return null;
}

export interface PlanInput {
  problem: ProblemSpec;
  /** The rows that any-table methods may use. */
  sample: Sample;
  design: GeneratedDesign | null;
  /** Every run of the design has a result. */
  complete: boolean;
  linked: LinkedPair[];
  /** The rows are a design that was made for one method, outside the studio, and the studio cannot use it. */
  elsewhere: boolean;
}

/** Why a method is left out for every output, or null. Several methods can share a reason, so the text names none of them. */
export function whyNot(method: MethodKey, { problem, sample, design, complete, linked, elsewhere }: PlanInput): string | null {
  const own = DESIGN_METHODS.find((m) => m === method);

  if (own) {
    if (elsewhere) return "the studio does not know the order of a design made elsewhere";

    if (design?.method !== own) return "only for runs of a sampling design for that method";

    if (!complete) return "a result for every run is required";
    // The links of a design made here are not checked: its inputs are independent.
    const [link] = sample.ids.length >= MIN_ROWS_FOR_LINKS ? strongLinks(linked, sample.ids.length) : [];

    return link ? linkText(link) : null;
  }

  if (elsewhere) return "the rows of a design for one method are not a random sample";

  if (design && independentRuns(design).length === 0) {
    return `the rows of ${design.method === "efast" ? "an" : "a"} ${designName(design.method)} follow paths, so they are not a random sample`;
  }

  const N = sample.ids.length;
  const D = problem.names.length;

  const polynomial = method === "pce" || method === "shapley";

  if (polynomial) {
    if (problem.marginals.some((m) => m.kind === "gaussian" && (m.low !== undefined || m.high !== undefined))) {
      return "a normal distribution with limits is not supported here";
    }

  }

  if (polynomial || method === "vkoga") {
    const [link] = strongLinks(linked, N);

    if (link) return linkText(link);
  }

  if (method === "vkoga" && D < 2) return "at least 2 inputs are required";

  if (polynomial || method === "hdmr" || method === "vkoga") {
    const dependent = findDependentInput(sample.x, problem.names);

    if (dependent) {
      return dependent.from.length === 0
        ? `${dependent.name} has the same value in every row`
        : `${dependent.name} follows from ${listText(dependent.from)}, so their effects cannot be told apart`;
    }

    if (polynomial) return N < 2 * (D + 1) ? `at least ${2 * (D + 1)} rows are required for ${D} inputs. There are ${N}` : null;
  }

  const least = method === "hdmr" ? leastRows(D) : method === "vkoga" ? VKOGA_ROWS : method === "rank" ? 3 : method === "hsic" ? 4 : null;

  if (least !== null) return N < least ? `at least ${least} rows are required. There are ${N}` : null;

  if (N < MIN_ROWS_FOR_DISTRIBUTIONS) {
    return `comparing distributions takes at least ${MIN_ROWS_FOR_DISTRIBUTIONS} ${design ? "independent runs" : "rows"}. There are ${N}`;
  }

  if (method === "pawn") {
    const name = emptySlices(problem, sample);

    if (name) return `the values of ${name} fill less than half of its range`;
  }

  return null;
}

/** Methods for any rows whose index is a share of the variance. */
const SHARES_VARIANCE: ReadonlySet<MethodKey> = new Set(["pce", "shapley", "hdmr", "vkoga", "rank"]);

/** Why a method is left out for one output, or null. */
export function whyNotOutput(method: MethodKey, { values }: YColumn): string | null {
  if (values.every((v) => v === values[0])) {
    if (SHARES_VARIANCE.has(method)) return "this output has the same value in every row, so it has no variance to share out";

    if (method === "hsic") return "this output has the same value in every row, so it depends on nothing";
  }

  return method === "borgonovo" && discreteValues(values) > 0 ? "this output has only a few different values, and delta needs a continuous output" : null;
}

/**
 * What PAWN gives an input that does nothing. Each slice holds N/10 rows, and
 * the median gap between their distribution and that of all rows is
 * 0.83 * sqrt((1 - 1/10) / (N/10)) (Kolmogorov distribution).
 */
export function pawnFloor(rows: number): number {
  return 0.8276 * Math.sqrt((PAWN_SLICES - 1) / rows);
}

/** Work that shares a fit runs as one task. The order is the order of the tabs. */
export const TASKS: readonly (readonly MethodKey[])[] = [
  ...DESIGN_METHODS.map((m: DesignMethod) => [m]),
  ["pce", "shapley"] satisfies GivenDataMethod[],
  ["hdmr"],
  ["vkoga"],
  ["rank"],
  ["borgonovo"],
  ["pawn"],
  ["optimal_transport"],
  ["hsic"],
];
