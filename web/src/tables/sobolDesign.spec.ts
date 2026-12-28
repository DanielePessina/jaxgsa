/** Real Sobol designs must be read right. Nothing else may pass, because a wrong yes gives wrong indices without a word. */

import { readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { initRust } from "../../../engines/rust/web/src/index";
import type { DesignConfig } from "@/site/model";
import { initJax, jaxKernels } from "@/site/jaxKernels";
import type { Kernels } from "@/site/kernels";
import { rustKernels } from "@/site/rustKernels";
import golden from "./sobol-tables.golden.json";
import { readSobolDesign, whyNoSobolDesign } from "./sobolDesign";
import { design, draws, generator, grid, hypercube, shuffled, toRows } from "./testTables";

const SOBOL = (baseN: number, seed = 1): DesignConfig => ({ baseN, calcSecondOrder: false, seed });

const ENGINES: [string, Kernels][] = [["JAX", jaxKernels], ["Rust", rustKernels]];

beforeAll(async () => {
  await initJax();
  await initRust(readFileSync(new URL("../../../engines/rust/web/wasm/jaxgsa_rust.wasm", import.meta.url)));
});

const accepted = (table: number[][]) => readSobolDesign(toRows(table)) !== null;

function indices(kernels: Kernels, x: number[][], y: number[]) {
  const reading = readSobolDesign(toRows(x));

  if (!reading) throw new Error(whyNoSobolDesign(toRows(x)));

  return kernels.sobol(reading.design, Float64Array.from(y));
}

function expectClose(got: Float64Array, want: ArrayLike<number>) {
  expect(got).toHaveLength(want.length);
  got.forEach((v, j) => expect(v).toBeCloseTo(want[j], 9));
}

describe("a Sobol design that was made elsewhere", () => {
  it.each(golden.map((t) => [t.name, t] as const))("%s: gives the indices of Python", (_, t) => {
    const reading = readSobolDesign(toRows(t.x));
    expect(reading?.design.baseN).toBe(t.baseN);
    expect(reading?.extraRows).toBe(t.name.includes("second") ? t.baseN * t.inputs : 0);

    for (const [, kernels] of ENGINES) {
      const { S1, ST } = indices(kernels, t.x, t.y);
      expectClose(S1, t.S1);
      expectClose(ST, t.ST);
    }
  });

  /** The parts of a second-order design, for every order in which a program can write them. */
  const source = golden.find((t) => t.name.startsWith("SALib, second order"))!;
  const D = source.inputs;
  const step = 2 * D + 2;
  const PLACES = { A: [0], AB: [1, 2, 3], BA: [4, 5, 6], B: [7] };

  const arrange = (parts: (keyof typeof PLACES)[], stacked: boolean) => {
    const places = parts.flatMap((p) => PLACES[p]);
    const bases = Array.from({ length: source.baseN }, (_, i) => i);
    const order = stacked ? places.flatMap((p) => bases.map((i) => i * step + p)) : bases.flatMap((i) => places.map((p) => i * step + p));

    return { x: order.map((r) => source.x[r]), y: order.map((r) => source.y[r]) };
  };

  it.each([
    [["A", "AB", "B"], false], [["A", "AB", "B"], true], [["A", "AB", "BA", "B"], true], [["A", "B", "AB"], false], [["A", "B", "AB"], true],
    [["A", "B", "AB", "BA"], false], [["A", "B", "AB", "BA"], true],
  ] as const)("reads the layout %j, in blocks: %s", (parts, stacked) => {
    const { x, y } = arrange([...parts], stacked);
    const { S1, ST } = indices(jaxKernels, x, y);
    expectClose(S1, source.S1);
    expectClose(ST, source.ST);
  });

  it("reads mixed rows that are B with a value from A, by changing the names of A and B", () => {
    const want = arrange(["B", "BA", "A"], false);
    const { S1, ST } = indices(jaxKernels, want.x, want.y);

    for (const stacked of [false, true]) {
      const { x, y } = arrange(["A", "B", "BA"], stacked);
      const got = indices(jaxKernels, x, y);
      expectClose(got.S1, S1);
      expectClose(got.ST, ST);
    }
  });

  it.each([2, 3, 8, 20])("reads designs of the studio with %i inputs, also rounded or in whole numbers", (inputs) => {
    for (const seed of [1, 2, 3]) {
      for (const digits of [6, 3]) expect(accepted(design("sobol", inputs, SOBOL(64, seed), digits))).toBe(true);
      expect(accepted(design("sobol", inputs, SOBOL(256, seed)).map((r) => r.map(Math.round)))).toBe(true);
    }
  });
});

describe("tables that are no Sobol design", () => {
  it("refuses random samples, Latin hypercubes and the other designs", () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      const random = generator(seed);

      for (const [inputs, rows] of [[2, 256], [3, 160], [3, 256], [8, 320]]) {
        expect(accepted(draws(rows, inputs, random))).toBe(false);
        expect(accepted(draws(rows, inputs, random, 2))).toBe(false);
        expect(accepted(hypercube(rows, inputs, random))).toBe(false);
      }

      expect(accepted(design("morris", 4, { nTrajectories: 24, nLevels: 4, seed }))).toBe(false);
      expect(accepted(design("kucherenko", 3, { nSamples: 448, seed }))).toBe(false);
      expect(accepted(design("efast", 3, { nPerCurve: 260, M: 4, seed }))).toBe(false);
    }
  });

  /** Runs that are repeated, or a grid with two levels: every mixed row has the values of its A and B. */
  it("refuses grids and repeated runs, also when their rows have the pattern", () => {
    for (const levels of [[2, 32], [32, 2], [8, 8], [4, 4, 4], [2, 2, 2, 2, 2], [5, 4, 4], [16, 5]]) {
      const all = grid(levels);
      const D = levels.length;

      for (const table of [all, all.map((r) => [...r].reverse())]) {
        expect(accepted(table)).toBe(false);

        for (const k of [2, 4, D + 2, 2 * D + 2]) {
          expect(accepted(table.flatMap((r) => Array.from({ length: k }, () => r)))).toBe(false);
          expect(accepted(Array.from({ length: k }, () => table).flat())).toBe(false);
        }
      }
    }

    const noise = draws(40, 3, generator(1)).flatMap((r) => Array.from({ length: 5 }, () => r));
    expect(accepted(noise)).toBe(false);
    expect(whyNoSobolDesign(toRows(noise))).toBe("The rows have the pattern of a Sobol design, but the values of x1 in its two base samples are not random.");
  });

  it("refuses a study around one point", () => {
    for (const both of [false, true]) {
      const table = Array.from({ length: 40 }, (_, i) => (both && i % 2 ? -1 : 1) * (0.01 + i / 100)).flatMap((d) => [[0, 0, 0], [d, 0, 0], [0, d, 0], [0, 0, d], [d, d, d]]);
      expect(accepted(table)).toBe(false);
    }
  });

  it("refuses a design with one input, or with fewer than 16 base points", () => {
    expect(accepted(design("sobol", 1, SOBOL(64)))).toBe(false);
    expect(accepted(design("sobol", 3, SOBOL(8)))).toBe(false);
    expect(whyNoSobolDesign(toRows(design("sobol", 3, SOBOL(8))))).toBe("A Sobol design with 3 inputs needs at least 80 rows here. There are 40.");
  });
});

/** A copy of the list with `cut` items at `at` replaced by `items`. */
const splice = <T,>(list: T[], at: number, cut: number, ...items: T[]): T[] => [...list.slice(0, at), ...items, ...list.slice(at + cut)];

describe("a damaged Sobol design", () => {
  const whole = design("sobol", 3, SOBOL(64));
  const blocks = Array.from({ length: 5 }, (_, p) => Array.from({ length: 64 }, (_, i) => whole[i * 5 + p])).flat();

  type Damage = (t: number[][], at: number, random: () => number) => number[][];

  const DAMAGE = {
    "one value changed": (t, at, random) => splice(t, at, 1, splice(t[at], Math.floor(random() * 3), 1, 10 * random())),
    "one row missing": (t, at) => splice(t, at, 1),
    "one row twice": (t, at) => splice(t, at, 0, t[at]),
    "two rows changed places": (t, at) => t.map((r, i) => (i === at ? t[(at + 7) % t.length] : i === (at + 7) % t.length ? t[at] : r)),
    "cut off": (t, at) => t.slice(0, t.length - 1 - (at % 4)),
    shuffled: (t, _, random) => shuffled(t, random),
    sorted: (t) => [...t].sort((a, b) => a[0] - b[0]),
    "one more input": (t, _, random) => t.map((r) => [...r, random()]),
    "one input left out": (t, at) => t.map((r) => splice(r, at % 3, 1)),
  } satisfies Record<string, Damage>;

  it.each(Object.entries<Damage>(DAMAGE))("%s", (_, damage) => {
    const random = generator(7);

    for (const table of [whole, blocks]) {
      for (let k = 0; k < 40; k++) expect(accepted(damage(table, Math.floor(random() * table.length), random))).toBe(false);
    }
  });

  it("names the rows that do not fit, by their place in the file", () => {
    // Base point 11 has rows 50 to 54. The file has a header.
    const table = toRows(splice(whole, 52, 1, splice(whole[52], 0, 1, 9.5)));
    expect(whyNoSobolDesign({ ...table, rows: table.rows.map((r) => r + 1) })).toBe("Rows 52 and 54 have different values of x1. In a complete Sobol design they are equal.");
    const block = toRows(splice(blocks, 70, 1, splice(blocks[70], 1, 1, 9.5)));
    expect(whyNoSobolDesign(block)).toMatch(/^Rows \d+ and \d+ have different values of x2\./);
    expect(whyNoSobolDesign(toRows(splice(whole, 52, 1)))).toMatch(/^Rows 5\d and 5\d have different values of x\d\./);
    expect(whyNoSobolDesign(toRows(whole.slice(0, -2)))).toBe("318 rows are not a complete Sobol design. With 3 inputs, each base point has 5 or 8 rows.");
    expect(whyNoSobolDesign(toRows(draws(320, 3, generator(1))))).toBe("The rows do not repeat the values of each other in the order of a Sobol design.");
  });
});
