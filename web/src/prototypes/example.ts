/** A made-up reactor model, used for the example table and the example study. */

import type { GeneratedDesign } from "@/site/engine";
import { runTable, toCsv, type OutCell } from "@/tables/exportTable";

export const EXAMPLE_INPUTS = [
  { name: "Temperature (°C)", low: "60", high: "90" },
  { name: "Catalyst (g/L)", low: "0.5", high: "2.5" },
  { name: "Residence time (min)", low: "10", high: "40" },
  { name: "pH", low: "6", high: "8" },
];

export const EXAMPLE_OUTPUT = "Yield (%)";

function reactor(x: ArrayLike<number>) {
  const rate = Math.exp((x[0] - 75) / 18) * x[1] ** 0.6;
  const conversion = 100 * (1 - Math.exp(-0.035 * rate * x[2])) - 3 * (x[3] - 7) ** 2;

  return { conversion, purity: 99 - 0.12 * (x[0] - 60) - 0.02 * conversion };
}

/** A lab export with extra columns, two blanks and one "n/a". */
export function exampleCsv(): string {
  let seed = 7;

  const random = () => {
    seed = (seed * 48271) % 2147483647;

    return seed / 2147483647;
  };

  const rows = Array.from({ length: 400 }, (_, i): OutCell[] => {
    const x = EXAMPLE_INPUTS.map((c) => Number((Number(c.low) + random() * (Number(c.high) - Number(c.low))).toFixed(3)));
    const y = reactor(x);
    const gap = i === 76;

    return [
      `EXP-${String(i + 1).padStart(4, "0")}`,
      ["Ana", "Ben", "Chloe"][i % 3],
      ...x.map((v, j) => ((i === 3 && j === 0) || (i === 50 && j === 2) ? null : v)),
      2,
      gap ? "n/a" : Number(y.conversion.toFixed(3)),
      Number(y.purity.toFixed(3)),
    ];
  });

  return toCsv([
    ["Sample ID", "Operator", ...EXAMPLE_INPUTS.map((c) => c.name), "Reactor volume (L)", "Yield (%)", "Purity (%)"],
    ...rows,
  ]);
}

/** The run table of `design`, filled in by the reactor model and sorted by result. */
export function exampleReturn(design: GeneratedDesign): string {
  const D = design.nParams;
  const [head, ...rows] = runTable(design, [EXAMPLE_OUTPUT]);

  const filled = rows.map((r, i): OutCell[] => {
    const x = Array.from({ length: 4 }, (_, j) => design.samples[i * D + (j % D)]);

    return [...r.slice(0, -1), Number(reactor(x).conversion.toFixed(5))];
  });

  return toCsv([head, ...filled.sort((a, b) => Number(b.at(-1)) - Number(a.at(-1)))]);
}
