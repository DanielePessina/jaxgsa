/** Which tables look like a design for one method. Ordinary data must not. */

import { describe, expect, it } from "vitest";
import { findStepPattern } from "./study";
import { design, draws, generator, grid, hypercube, shuffled, toRows } from "./testTables";

const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

const flagged = (table: number[][]) => findStepPattern(toRows(table)) !== null;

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
