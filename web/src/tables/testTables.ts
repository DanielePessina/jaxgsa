/** Tables for the tests: ordinary data, grids, and the designs of the studio as rows of numbers. */

import type { ProblemSpec } from "@/jaxgsa/sampling";
import { splitmix32 } from "@/jaxgsa/sobol/sampler";
import { generateDesign } from "@/site/engine";
import type { DesignConfig, DesignKind } from "@/site/model";

export const generator = (seed: number) => {
  const next = splitmix32(seed);

  return () => next() / 4294967296;
};

export function shuffled<T>(list: T[], random: () => number): T[] {
  const out = [...list];

  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }

  return out;
}

/** A copy of the list with `cut` items at `at` replaced by `items`. */
export const splice = <T,>(list: T[], at: number, cut: number, ...items: T[]): T[] => [...list.slice(0, at), ...items, ...list.slice(at + cut)];

export const toRows = (table: number[][]) => ({
  inputNames: table[0].map((_, j) => `x${j + 1}`), x: Float64Array.from(table.flat()), rows: table.map((_, i) => i),
});

export const draws = (rows: number, inputs: number, random: () => number, levels = 0) =>
  Array.from({ length: rows }, () => Array.from({ length: inputs }, () => (levels > 0 ? Math.floor(random() * levels) : random())));

export function hypercube(rows: number, inputs: number, random: () => number): number[][] {
  const columns = Array.from({ length: inputs }, () => shuffled(Array.from({ length: rows }, (_, i) => (i + random()) / rows), random));

  return Array.from({ length: rows }, (_, i) => columns.map((c) => c[i]));
}

/** Every combination of the levels. The last input changes fastest. */
export const grid = (levels: number[]): number[][] =>
  levels.reduce<number[][]>((rows, n) => rows.flatMap((r) => Array.from({ length: n }, (_, v) => [...r, v])), [[]]);

export function design(kind: DesignKind, inputs: number, config: DesignConfig, digits = 6): number[][] {
  const problem: ProblemSpec = {
    names: Array.from({ length: inputs }, (_, j) => `x${j}`),
    marginals: Array.from({ length: inputs }, () => ({ kind: "uniform" as const, low: 0, high: 10 })),
  };

  const { samples, nRuns } = generateDesign(kind, problem, config);

  return Array.from({ length: nRuns }, (_, i) => Array.from(samples.subarray(i * inputs, (i + 1) * inputs), (v) => Number(v.toPrecision(digits))));
}
