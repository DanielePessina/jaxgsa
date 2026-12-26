/** The example models against the Python code of the same formulas, and the texts against the examples. */

import { describe, expect, it } from "vitest";
import { EXAMPLE_TEXT, type ExampleText } from "./exampleText";
import { campbell2d, spill } from "./exampleModels";
import { EXAMPLES, exampleRecipe, filledDesign, findExample } from "./examples";

const line = (low: number, high: number, i: number) => low + ((high - low) * i) / 63;

/** Relative error, or absolute error below 1. */
const expectNear = (got: number, want: number) => expect(Math.abs(got - want) / Math.max(1, Math.abs(want))).toBeLessThan(1e-9);

const SPILL_ROWS = [[10, 0.07, 1.505, 30.1525], [7.3, 0.021, 0.4, 30.29], [12.6, 0.115, 2.9, 30.02]];

const CAMPBELL_ROWS = [[0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4], [-0.7, 4.2, -0.4, 0.9, -0.9, 1.1, 4.8, -0.3], [4.9, 0.2, 3.3, -0.8, 4.1, 2.2, -0.6, 1.7]];

/** Two positions on a grid of 64 x 64 points, and the output for the three rows. Python with float64. */
const SPILL_VALUES: [number, number, number[]][] = [
  [0, 5, [16.83905802698877, 22.442954359399117, 16.55344684000492]],
  [10, 20, [8.259242959204201, 9.978745346878215, 8.253904431292108]],
  [31, 31, [5.337677850723816, 3.857986030201089, 5.814206267567728]],
  [31, 32, [60.00722242208736, 3.9019608717705716, 5.7842276301425155]],
  [50, 40, [13.077002982445546, 1.4420549700931635, 16.44426793397774]],
  [63, 63, [8.150562110413503, 1.706177523966757, 10.242964833811346]],
];

const CAMPBELL_VALUES: [number, number, number[]][] = [
  [0, 0, [4.727371741312077, 5.926950525119537, 4.605685327476727]],
  [31, 32, [10.056417025538977, 5.9088265017062565, 8.477764191592641]],
  [16, 47, [11.970183784777273, 6.234535944973395, 6.767287863012145]],
  [47, 16, [8.462519601294176, 5.669137990365486, 6.775408211900059]],
  [50, 55, [18.821970129976965, 7.362302550877274, 6.3275714291680405]],
  [63, 63, [27.92631860961419, 8.999742818117157, 1.9447138295821134]],
];

describe("example models", () => {
  it.each(SPILL_VALUES)("spill at point %i, %i", (i, j, want) => {
    SPILL_ROWS.forEach((x, r) => expectNear(spill(x, line(0, 3, i), line(0.3, 60, j)), want[r]));
  });

  it.each(CAMPBELL_VALUES)("Campbell2D at point %i, %i", (i, j, want) => {
    CAMPBELL_ROWS.forEach((x, r) => expectNear(campbell2d(x, line(-90, 90, i), line(-90, 90, j)), want[r]));
  });

  it("Campbell2D has a value where a height is 0", () => {
    expect(campbell2d([0, 0, 0, 1, 0, 0, 0, 2], 0, 0)).toBe(3);
  });

  it("the place and the time of the second spill have no effect before it", () => {
    expect(spill([10, 0.07, 0.1, 30.01], 0.5, 15)).toBe(spill([10, 0.07, 2.9, 30.29], 0.5, 15));
  });
});

describe.each(EXAMPLES)("the $label example", (example) => {
  const text: ExampleText = EXAMPLE_TEXT[example.id];

  it("has a text for every input and output", () => {
    expect(text.inputs).toHaveLength(example.inputs.length);
    expect(text.outputs).toHaveLength(example.outputs.length);
    expect(text.equation).toMatch(/^<math/);
    expect(text.noUnits === null).toBe(text.inputs.every((i) => i.unit !== undefined));
  });

  it("is found again from its study, and fills every output", () => {
    const recipe = exampleRecipe(example);
    expect(findExample(recipe)).toBe(example);
    const middle = recipe.problem.marginals.map((m) => (m.kind === "uniform" ? 0.4 * m.low + 0.6 * m.high : 0.5));
    // SAFETY: the examples read only these fields of a design.
    const design = { problem: recipe.problem, samples: Float64Array.from(middle), nParams: middle.length, nRuns: 1 } as Parameters<typeof filledDesign>[1];
    const y = example.evaluate(design).map((column) => column[0]);
    expect(y).toHaveLength(example.outputs.length);
    expect(y.every(Number.isFinite)).toBe(true);
    expect(filledDesign(example, design).trim().endsWith(y.join(","))).toBe(true);
  });
});
