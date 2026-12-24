/** Example studies: a made-up reactor, and the benchmark functions of jaxgsa. */

import { DEMOS } from "@/site/demos";
import { DEFAULT_DESIGN_FORM } from "@/site/designForm";
import { recipeOf } from "./recipe";
import { rowsFromProblem, rowToSpec, type ProblemRow } from "@/site/problemRows";
import type { GeneratedDesign } from "@/site/model";
import { runTable, toCsv, type DesignRecipe, type OutCell } from "@/tables/exportTable";

export interface Example {
  id: string;
  label: string;
  /** What the model is, in one line. */
  about: string;
  inputs: ProblemRow[];
  output: string;
  evaluate: (design: GeneratedDesign) => Float64Array;
  /** Exact indices, for the benchmark functions. */
  reference: { S1: number[]; ST: number[] } | null;
}

const uniform = (name: string, low: string, high: string): ProblemRow => ({
  name, dist: "uniform", low, high, mean: "", variance: "", gLow: "", gHigh: "",
});

const REACTOR_INPUTS = [
  uniform("Temperature (°C)", "60", "90"),
  uniform("Catalyst (g/L)", "0.5", "2.5"),
  uniform("Residence time (min)", "10", "40"),
  uniform("pH", "6", "8"),
];

function reactor(x: ArrayLike<number>) {
  const rate = Math.exp((x[0] - 75) / 18) * x[1] ** 0.6;
  const conversion = 100 * (1 - Math.exp(-0.035 * rate * x[2])) - 3 * (x[3] - 7) ** 2;

  return { conversion, purity: 99 - 0.12 * (x[0] - 60) - 0.02 * conversion };
}

export const EXAMPLES: Example[] = [
  {
    id: "reactor",
    label: "Reactor",
    about: "A made-up reactor model with four inputs.",
    inputs: REACTOR_INPUTS,
    output: "Yield (%)",
    evaluate: ({ samples, nParams, nRuns }) =>
      Float64Array.from({ length: nRuns }, (_, r) => reactor(samples.subarray(r * nParams, (r + 1) * nParams)).conversion),
    reference: null,
  },
  ...DEMOS.map((d) => ({
    id: d.id,
    label: d.label,
    about: d.formula,
    inputs: rowsFromProblem(d.problem),
    output: "y",
    evaluate: (design: GeneratedDesign) => d.evaluate(design),
    reference: d.reference,
  })),
];

/** The example whose study this is exactly, so that its model can fill the table. */
export function findExample({ problem, outputs }: DesignRecipe): Example | null {
  const key = JSON.stringify([problem.names, problem.marginals, outputs]);

  return EXAMPLES.find((e) => JSON.stringify([e.inputs.map((i) => i.name), e.inputs.map((i) => rowToSpec(i).spec), [e.output]]) === key) ?? null;
}

/** A Sobol design for an example, large enough for steady results. */
export const exampleRecipe = (example: Example): DesignRecipe =>
  recipeOf({ inputs: example.inputs, outputs: [{ name: example.output }], method: "sobol", size: { ...DEFAULT_DESIGN_FORM, baseN: "512" } });

/** A lab export with extra columns. */
export function exampleTable(): string {
  let seed = 7;

  const random = () => {
    seed = (seed * 48271) % 2147483647;

    return seed / 2147483647;
  };

  const rows = Array.from({ length: 400 }, (_, i): OutCell[] => {
    const x = REACTOR_INPUTS.map((c) =>
      Number((Number(c.low) + random() * (Number(c.high) - Number(c.low))).toFixed(3)),
    );

    const y = reactor(x);

    return [
      `EXP-${String(i + 1).padStart(4, "0")}`,
      ["Ana", "Ben", "Chloe"][i % 3],
      ...x,
      2,
      Number(y.conversion.toFixed(3)),
      Number(y.purity.toFixed(3)),
    ];
  });

  return toCsv([
    ["Sample ID", "Operator", ...REACTOR_INPUTS.map((c) => c.name), "Reactor volume (L)", "Yield (%)", "Purity (%)"],
    ...rows,
  ]);
}

/** The table of `design`, filled in by the example model. */
export function filledDesign(example: Example, design: GeneratedDesign): string {
  const y = example.evaluate(design);
  const [head, ...rows] = runTable(design, [example.output]);

  return toCsv([head, ...rows.map((r, i) => [...r.slice(0, -1), y[i]])]);
}
