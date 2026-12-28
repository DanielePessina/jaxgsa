/** Which tables look like a design for one method. Ordinary data must not. */

import { describe, expect, it } from "vitest";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { splitmix32 } from "@/jaxgsa/sobol/sampler";
import { generateDesign } from "@/site/engine";
import type { DesignConfig, DesignKind } from "@/site/model";
import { findStepPattern } from "./study";

const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

const generator = (seed: number) => {
  const next = splitmix32(seed);

  return () => next() / 4294967296;
};

function shuffled<T>(list: T[], random: () => number): T[] {
  const out = [...list];

  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }

  return out;
}

const flagged = (table: number[][]) =>
  findStepPattern({ inputNames: table[0].map((_, j) => `x${j}`), x: Float64Array.from(table.flat()), rows: table.map((_, i) => i) }) !== null;

const draws = (rows: number, inputs: number, random: () => number, levels = 0) =>
  Array.from({ length: rows }, () => Array.from({ length: inputs }, () => (levels > 0 ? Math.floor(random() * levels) : random())));

function hypercube(rows: number, inputs: number, random: () => number): number[][] {
  const columns = Array.from({ length: inputs }, () => shuffled(Array.from({ length: rows }, (_, i) => (i + random()) / rows), random));

  return Array.from({ length: rows }, (_, i) => columns.map((c) => c[i]));
}

/** Every combination of the levels. The last input changes fastest. */
const grid = (levels: number[]): number[][] =>
  levels.reduce<number[][]>((rows, n) => rows.flatMap((r) => Array.from({ length: n }, (_, v) => [...r, v])), [[]]);

function design(kind: DesignKind, inputs: number, config: DesignConfig, digits = 6): number[][] {
  const problem: ProblemSpec = {
    names: Array.from({ length: inputs }, (_, j) => `x${j}`),
    marginals: Array.from({ length: inputs }, () => ({ kind: "uniform" as const, low: 0, high: 10 })),
  };

  const { samples, nRuns } = generateDesign(kind, problem, config);

  return Array.from({ length: nRuns }, (_, i) => Array.from(samples.subarray(i * inputs, (i + 1) * inputs), (v) => Number(v.toPrecision(digits))));
}

/** `SALib.sample.sobol` with `calc_second_order=True`: A, the rows with one input of B, the rows with one input of A, B. */
const secondOrder = (base: number, inputs: number, random: () => number) =>
  Array.from({ length: base }, () => draws(2, inputs, random)).flatMap(([a, b]) => [
    a, ...a.map((_, j) => a.map((v, k) => (k === j ? b[k] : v))), ...b.map((_, j) => b.map((v, k) => (k === j ? a[k] : v))), b,
  ]);

describe("a table that looks like a design for one method", () => {
  it.each([2, 3, 5, 12])("is a Saltelli design with %i inputs", (inputs) => {
    expect(flagged(design("sobol", inputs, { baseN: 64, calcSecondOrder: false, seed: 1 }))).toBe(true);
    expect(flagged(secondOrder(32, inputs, generator(3)))).toBe(true);
    // Rounded, as in a spreadsheet, and cut off.
    expect(flagged(design("sobol", inputs, { baseN: 64, calcSecondOrder: false, seed: 1 }, 3).slice(0, 150))).toBe(true);
  });

  it.each([3, 4, 8, 20])("is a Morris design with %i inputs", (inputs) => {
    for (const seed of SEEDS) expect(flagged(design("morris", inputs, { nTrajectories: 20, nLevels: 4, seed })), `seed ${seed}`).toBe(true);
  });
});

describe("ordinary data", () => {
  it.each([[1, 60], [2, 30], [3, 200], [8, 400]])("passes with %i inputs and %i rows", (inputs, rows) => {
    for (const seed of SEEDS) {
      const random = generator(seed);
      expect(flagged(draws(rows, inputs, random))).toBe(false);
      expect(flagged(hypercube(rows, inputs, random))).toBe(false);

      for (const levels of [2, 3, 5, 10]) expect(flagged(draws(rows, inputs, random, levels)), `${levels} levels, seed ${seed}`).toBe(false);
    }
  });

  it.each([[[2, 2, 2, 2]], [[2, 2, 2, 2, 2, 2]], [[3, 3, 3]], [[5, 5]], [[10, 10]], [[4, 4, 4]], [[2, 3, 5]], [[6, 5, 4, 3]], [[3, 3, 3, 3, 3]]])("passes as a grid with levels %j", (levels) => {
    const all = grid(levels);
    expect(flagged(all), "in order").toBe(false);
    expect(flagged(all.map((r) => [...r].reverse())), "first input fastest").toBe(false);
    expect(flagged(all.filter((_, i) => i % 9 !== 4)), "with rows left out").toBe(false);
    expect(flagged(all.flatMap((r) => [r, r])), "every run twice").toBe(false);

    for (const seed of SEEDS) expect(flagged(shuffled(all, generator(seed))), `random order, seed ${seed}`).toBe(false);
  });

  it("passes as a random sample or an eFAST design of the studio", () => {
    expect(flagged(design("random", 4, { nSamples: 500, seed: 0 }))).toBe(false);
    expect(flagged(design("efast", 3, { nPerCurve: 257, M: 4, seed: 1 }))).toBe(false);
  });
});
