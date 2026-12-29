/** Real eFAST designs must be read right. Nothing else may pass, because a wrong yes gives wrong indices without a word. */

import { readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { initRust } from "../../../engines/rust/web/src/index";
import type { MarginalSpec } from "@/jaxgsa/sampling";
import type { DesignConfig } from "@/site/model";
import { initJax, jaxKernels } from "@/site/jaxKernels";
import { rustKernels } from "@/site/rustKernels";
import golden from "./efast-tables.golden.json";
import { readEfastDesign, whyNoEfastDesign } from "./efastDesign";
import { design, draws, generator, grid, hypercube, shuffled, splice, toRows } from "./testTables";

const EFAST = (nPerCurve: number, seed = 1, M = 4): DesignConfig => ({ nPerCurve, M, seed });

const NO_RANGE: MarginalSpec = { kind: "uniform", low: 0, high: 1 };

beforeAll(async () => {
  await initJax();
  await initRust(readFileSync(new URL("../../../engines/rust/web/wasm/jaxgsa_rust.wasm", import.meta.url)));
});

const accepted = (table: number[][]) => readEfastDesign(toRows(table)) !== null;

function expectClose(got: Float64Array, want: ArrayLike<number>) {
  expect(got).toHaveLength(want.length);
  got.forEach((v, j) => expect(v).toBeCloseTo(want[j], 9));
}

describe("an eFAST design that was made elsewhere", () => {
  it.each(golden.map((t) => [t.name, t] as const))("%s: gives the indices of Python", (_, t) => {
    const marginals = t.normal?.map((n): MarginalSpec => (n ? { kind: "gaussian", mean: n[0], variance: n[1] } : NO_RANGE));
    const reading = readEfastDesign(toRows(t.x), marginals);
    expect(reading).toMatchObject({ nParams: t.inputs, nPerCurve: t.nPerCurve, M: t.M });

    for (const kernels of [jaxKernels, rustKernels]) {
      const { S1, ST } = kernels.efast(reading!, Float64Array.from(t.y));
      expectClose(S1, t.S1);
      expectClose(ST, t.ST);
    }
  });

  it("needs the distribution of normal inputs, and takes the mean and variance of the column", () => {
    const { x } = golden.find((t) => t.normal)!;
    expect(accepted(x)).toBe(false);
    expect(whyNoEfastDesign(toRows(x))).toBe("In rows 1 to 257, the values of x1 do not go up and down evenly, as in an eFAST design. If this input has a normal distribution, set it in the header of its column.");

    const marginals = [0, 1, 2].map((j): MarginalSpec => {
      const mean = x.reduce((sum, r) => sum + r[j], 0) / x.length;

      return j === 1 ? NO_RANGE : { kind: "gaussian", mean, variance: x.reduce((sum, r) => sum + (r[j] - mean) ** 2, 0) / (x.length - 1) };
    });

    expect(readEfastDesign(toRows(x), marginals)).toMatchObject({ nPerCurve: 257, M: 4 });
  });

  it.each([[2, 4], [3, 4], [3, 6], [8, 4], [12, 4]])("reads designs of the studio with %i inputs and M = %i", (inputs, M) => {
    const least = 4 * M * M * (inputs - 1) + 1;

    for (const seed of [1, 2, 3]) {
      for (const size of [least, least + 7, 2 * least]) {
        for (const digits of [15, 4]) expect(readEfastDesign(toRows(design("efast", inputs, EFAST(size, seed, M), digits)))).toMatchObject({ nPerCurve: size, M });
      }
    }
  });
});

describe("tables that are no eFAST design", () => {
  it("refuses random samples, Latin hypercubes and the other designs", () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      const random = generator(seed);

      // The smallest size has 5 rows per curve, where chance could do most.
      for (const [inputs, rows] of [[2, 10], [2, 256], [3, 27], [3, 771], [8, 320]]) {
        for (let k = 0; k < 20; k++) {
          for (const levels of [0, 2, 3]) expect(accepted(draws(rows, inputs, random, levels))).toBe(false);
          expect(accepted(hypercube(rows, inputs, random))).toBe(false);
        }
      }

      expect(accepted(design("morris", 4, { nTrajectories: 24, nLevels: 4, seed }))).toBe(false);
      expect(accepted(design("kucherenko", 3, { nSamples: 448, seed }))).toBe(false);
      expect(accepted(design("sobol", 3, { baseN: 64, calcSecondOrder: false, seed }))).toBe(false);
    }
  });

  it("refuses grids, repeated runs, sweeps of time and one value", () => {
    for (const levels of [[2, 32], [32, 2], [5, 2], [2, 5], [8, 8], [3, 3, 3], [4, 4, 4], [2, 2, 2, 2, 2], [16, 5]]) {
      for (const table of [grid(levels), grid(levels).map((r) => [...r].reverse())]) {
        for (const k of [1, 2, 3, 5]) {
          expect(accepted(table.flatMap((r) => Array.from({ length: k }, () => r)))).toBe(false);
          expect(accepted(Array.from({ length: k }, () => table).flat())).toBe(false);
        }
      }
    }

    expect(accepted(Array.from({ length: 200 }, (_, i) => [i, 200 - i]))).toBe(false);
    expect(accepted(Array.from({ length: 200 }, (_, i) => [Math.sin(i / 3), Math.cos(i / 40)]))).toBe(false);
    expect(accepted(Array.from({ length: 200 }, () => [1, 1]))).toBe(false);
  });
});

describe("a damaged eFAST design", () => {
  const whole = design("efast", 3, EFAST(129));

  type Damage = (t: number[][], at: number, random: () => number) => number[][];

  const DAMAGE = {
    "one value changed": (t, at) => splice(t, at, 1, splice(t[at], at % 3, 1, (t[at][at % 3] + 5) % 10)),
    "one row missing": (t, at) => splice(t, at, 1),
    "one row twice": (t, at) => splice(t, at, 0, t[at]),
    "one curve missing": (t, at) => splice(t, 129 * (at % 3), 129),
    "one input less, and its rows too": (t) => t.slice(0, 258).map((r) => r.slice(1)),
    shuffled: (t, _, random) => shuffled(t, random),
    sorted: (t) => [...t].sort((a, b) => a[0] - b[0]),
    "curves in another order": (t) => [...t.slice(129), ...t.slice(0, 129)],
    "one more input": (t, _, random) => t.map((r) => [...r, random()]),
    "inputs in another order": (t) => t.map((r) => [r[1], r[0], r[2]]),
  } satisfies Record<string, Damage>;

  it.each(Object.entries<Damage>(DAMAGE))("%s", (_, damage) => {
    const random = generator(7);

    for (let k = 0; k < 40; k++) expect(accepted(damage(whole, Math.floor(random() * whole.length), random))).toBe(false);
  });

  it("names what does not fit, by its place in the file", () => {
    // The file has a header, so the first row of the design is row 2.
    const why = (t: number[][]) => {
      const table = toRows(t);

      return whyNoEfastDesign({ ...table, rows: table.rows.map((r) => r + 1) });
    };


    for (const wrong of [99, whole[150][1] + 0.3]) {
      expect(why(splice(whole, 150, 1, splice(whole[150], 1, 1, wrong)))).toBe("The value of x2 in row 152 does not fit. In an eFAST design, the values of each input go up and down evenly.");
    }

    expect(why(splice(whole, 150, 1))).toBe("386 rows are not a complete eFAST design. It has one curve for each of the 3 inputs, and all curves have the same number of rows.");
    expect(why(shuffled(whole, generator(1)))).toMatch(/^In rows 2 to 130, the values of x1 do not go up and down evenly, as in an eFAST design\. If/);
    expect(why(whole.slice(0, 12))).toBe("An eFAST design with 3 inputs needs at least 27 rows. There are 12.");
    expect(why(whole.map((r) => r.slice(0, 1)))).toBe("An eFAST design has at least 2 inputs.");
  });
});
