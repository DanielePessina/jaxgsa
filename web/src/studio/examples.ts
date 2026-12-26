/** Example studies: a made-up reactor, two published models, and the benchmark functions of jaxgsa. */

import { DEMOS, type DemoId } from "@/site/demos";
import { DEFAULT_DESIGN_FORM } from "@/site/designForm";
import { campbell2d, spill } from "./exampleModels";
import { recipeOf } from "./recipe";
import { rowsFromProblem, rowToSpec, type ProblemRow } from "@/site/problemRows";
import type { GeneratedDesign } from "@/site/model";
import { runTable, toCsv, type DesignRecipe, type OutCell } from "@/tables/exportTable";

export type ExampleId = DemoId | "reactor" | "spill" | "campbell2d";

export interface Example {
  id: ExampleId;
  label: string;
  /** What the model is, in one line. */
  about: string;
  inputs: ProblemRow[];
  outputs: string[];
  /** The output that shows first, when it is not the first one. */
  opensAt?: string;
  /** One column per output. */
  evaluate: (design: GeneratedDesign) => Float64Array[];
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

/** A place and a time after the first spill. The second one happens between 30.01 and 30.295. */
export const SPILL_POINTS = [0.5, 1.5, 2.5].flatMap((s) => [15, 40].map((t) => ({ name: `s${s}_t${t}`, s, t })));

/** The centre of the map from -90 to 90, and four points around it. */
export const CAMPBELL_POINTS = [[0, 0], [-60, -60], [-60, 60], [60, -60], [60, 60]].map(([z1, z2]) => ({ name: `y(${z1}, ${z2})`, z1, z2 }));

/** Run a model of one row for every row and every output. */
const perRow = (models: ((x: number[]) => number)[]) => ({ samples, nParams, nRuns }: GeneratedDesign) => {
  const rows = Array.from({ length: nRuns }, (_, r) => Array.from(samples.subarray(r * nParams, (r + 1) * nParams)));

  return models.map((model) => Float64Array.from(rows, model));
};

export const EXAMPLES: Example[] = [
  {
    id: "reactor",
    label: "Reactor",
    about: "A made-up reactor model with four inputs.",
    inputs: REACTOR_INPUTS,
    outputs: ["Yield (%)", "Purity (%)"],
    evaluate: perRow([(x) => reactor(x).conversion, (x) => reactor(x).purity]),
    reference: null,
  },
  {
    id: "spill",
    label: "Environmental model",
    about: "A pollutant is spilled twice into a channel. Three places, before and after the second spill.",
    inputs: [uniform("M", "7", "13"), uniform("D", "0.02", "0.12"), uniform("L", "0.01", "3"), uniform("tau", "30.01", "30.295")],
    outputs: SPILL_POINTS.map((p) => p.name),
    // Before the second spill, two of the four inputs have no effect.
    opensAt: "s0.5_t40",
    evaluate: perRow(SPILL_POINTS.map(({ s, t }) => (x) => spill(x, s, t))),
    reference: null,
  },
  {
    id: "campbell2d",
    label: "Campbell2D",
    about: "A test function with eight inputs and a map as output. Five points of the map.",
    inputs: Array.from({ length: 8 }, (_, i) => uniform(`x${i + 1}`, "-1", "5")),
    outputs: CAMPBELL_POINTS.map((p) => p.name),
    evaluate: perRow(CAMPBELL_POINTS.map(({ z1, z2 }) => (x) => campbell2d(x, z1, z2))),
    reference: null,
  },
  ...DEMOS.map((d) => ({
    id: d.id,
    label: d.label,
    about: d.formula,
    inputs: rowsFromProblem(d.problem),
    outputs: ["y"],
    evaluate: (design: GeneratedDesign) => [d.evaluate(design)],
    reference: d.reference,
  })),
];

/** The example whose study this is exactly, so that its model can fill the table. */
export function findExample({ problem, outputs }: DesignRecipe): Example | null {
  const key = JSON.stringify([problem.names, problem.marginals, outputs]);

  return EXAMPLES.find((e) => JSON.stringify([e.inputs.map((i) => i.name), e.inputs.map((i) => rowToSpec(i).spec), e.outputs]) === key) ?? null;
}

/** A Sobol design for an example, large enough for steady results. */
export const exampleRecipe = (example: Example): DesignRecipe =>
  recipeOf({ inputs: example.inputs, outputs: example.outputs.map((name) => ({ name })), method: "sobol", size: { ...DEFAULT_DESIGN_FORM, baseN: "512" } });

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
  const [head, ...rows] = runTable(design, example.outputs);

  return toCsv([head, ...rows.map((r, i) => [...r.slice(0, -y.length), ...y.map((column) => column[i])])]);
}
