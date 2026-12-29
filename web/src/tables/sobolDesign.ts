/**
 * Read a Sobol (Saltelli) design from the rows of a table that was sampled
 * elsewhere. A wrong yes would give wrong indices without a word, so every
 * cell has to fit. The rows must be complete and in their original order.
 */

import type { SobolDesign } from "@/jaxgsa/sobol/sample";
import type { TableData } from "./study";

export type Rows = Pick<TableData, "inputNames" | "x" | "rows">;

export interface SobolReading {
  /** The design as the engines take it: A, then A with one value from B for each input, then B. */
  design: SobolDesign;
  /** Rows of the table per base point. */
  step: number;
  /** The rows for second-order indices, which Sobol does not use here. */
  extraRows: number;
}

/**
 * The rows of one base point, in their order. A and B are the two random points. "AB" stands for one row per input:
 * A with the value of that input from B. "BA" is the reverse, and a design with both can give second-order indices.
 * jaxgsa and SALib write the first two layouts.
 */
const LAYOUTS = [["A", "AB", "B"], ["A", "AB", "BA", "B"], ["A", "B", "AB"], ["A", "B", "BA"], ["A", "B", "AB", "BA"]] as const;

type Part = (typeof LAYOUTS)[number][number];

/** Fewer base points say too little about whether A and B are random. */
const MIN_BASE = 16;

interface Layout {
  step: number;
  baseN: number;
  /** The first place of each part inside a base point. */
  place: Partial<Record<Part, number>>;
  /** The row at a place of a base point. */
  row: (base: number, place: number) => number;
}

/** Two rows that must have the same value of one input, and do not. */
interface Misfit {
  rows: [number, number];
  input: number;
}

/** Every layout that this number of rows can have: base point after base point, or all rows of A, then the next block. */
function layoutsFor(rows: number, D: number): Layout[] {
  return LAYOUTS.flatMap((parts) => {
    const place: Layout["place"] = {};
    let step = 0;

    for (const part of parts) {
      place[part] = step;
      step += part.length === 2 ? D : 1;
    }

    const baseN = rows / step;

    if (!Number.isInteger(baseN) || baseN < MIN_BASE) return [];

    return [
      { step, baseN, place, row: (base: number, at: number) => base * step + at },
      { step, baseN, place, row: (base: number, at: number) => at * baseN + base },
    ];
  });
}

/** Compare every mixed row of one base point with the A and B that it comes from. */
function findMisfit({ inputNames, x }: Rows, { place, row }: Layout, base: number): Misfit | null {
  const D = inputNames.length;

  for (const [mixed, own, other] of [["AB", "A", "B"], ["BA", "B", "A"]] as const) {
    const start = place[mixed];

    if (start === undefined) continue;

    for (let j = 0; j < D; j++) {
      for (let input = 0; input < D; input++) {
        const rows: [number, number] = [row(base, place[input === j ? other : own] ?? 0), row(base, start + j)];

        if (x[rows[0] * D + input] !== x[rows[1] * D + input]) return { rows, input };
      }
    }
  }

  return null;
}

function toReading({ inputNames, x, rows }: Rows, { step, baseN, place, row }: Layout): SobolReading {
  const D = inputNames.length;
  // When B gets the values from A, the two points change names.
  const [a, mixed, b] = place.AB === undefined ? [place.B, place.BA, place.A] : [place.A, place.AB, place.B];
  const places = [a ?? 0, ...inputNames.map((_, j) => (mixed ?? 0) + j), b ?? 0];
  const expandedToUnique = Int32Array.from({ length: baseN * places.length }, (_, i) => row(Math.floor(i / places.length), places[i % places.length]));

  return {
    design: { samples: x, nExpanded: expandedToUnique.length, expandedToUnique, baseN, nParams: D, calcSecondOrder: false },
    step,
    extraRows: rows.length - expandedToUnique.length,
  };
}

/**
 * The first input whose values in A and B are not two random samples, or -1. They must be unrelated and have the same
 * average. Repeated runs, some grids and studies around one point have the pattern of the rows, and fail here.
 */
function findUnrandom({ design: { samples, expandedToUnique, baseN, nParams: D } }: SobolReading): number {
  const values = (place: number, input: number) => Float64Array.from({ length: baseN }, (_, i) => samples[expandedToUnique[i * (D + 2) + place] * D + input]);

  // The bounds let through a chance of 4 standard errors, so that good designs pass.
  const mostRelated = Math.min(0.9, 4 / Math.sqrt(baseN));

  for (let input = 0; input < D; input++) {
    const a = values(0, input);
    const b = values(D + 1, input);
    const [meanA, meanB] = [a, b].map((v) => v.reduce((sum, t) => sum + t, 0) / baseN);
    let varA = 0;
    let varB = 0;
    let together = 0;

    for (let i = 0; i < baseN; i++) {
      varA += (a[i] - meanA) ** 2 / baseN;
      varB += (b[i] - meanB) ** 2 / baseN;
      together += ((a[i] - meanA) * (b[i] - meanB)) / baseN;
    }

    const constant = a.every((v) => v === a[0]) || b.every((v) => v === b[0]);

    if (constant || Math.abs(together) > mostRelated * Math.sqrt(varA * varB) || Math.abs(meanA - meanB) > 4 * Math.sqrt((varA + varB) / baseN)) return input;
  }

  return -1;
}

/** The layout in which every cell fits, whatever A and B are. */
function findLayout(table: Rows): Layout | null {
  const D = table.inputNames.length;

  if (D < 2) return null;

  return layoutsFor(table.rows.length, D).find((layout) => {
    for (let base = 0; base < layout.baseN; base++) if (findMisfit(table, layout, base)) return false;

    return true;
  }) ?? null;
}

/** The Sobol design that these rows are, or null. */
export function readSobolDesign(table: Rows): SobolReading | null {
  const layout = findLayout(table);
  const reading = layout && toReading(table, layout);

  return reading && findUnrandom(reading) < 0 ? reading : null;
}

interface Tried {
  /** Base points in which every cell fits. */
  fits: number;
  misfit: Misfit | null;
}

function tryLayout(table: Rows, layout: Layout): Tried {
  const found = Array.from({ length: layout.baseN }, (_, base) => findMisfit(table, layout, base));

  return { fits: found.filter((f) => f === null).length, misfit: found.find((f) => f !== null) ?? null };
}

/** Why the rows are not a Sobol design. Call it only when `readSobolDesign` finds none. */
export function whyNoSobolDesign(table: Rows): string {
  const { inputNames, rows } = table;
  const D = inputNames.length;

  if (D < 2) return "A Sobol design has at least 2 inputs.";
  const found = findLayout(table);

  if (found) {
    return `The rows have the pattern of a Sobol design, but the values of ${inputNames[findUnrandom(toReading(table, found))]} in its two base samples are not random.`;
  }

  const steps = [D + 2, 2 * D + 2];
  const whole = steps.map((step) => rows.length - (rows.length % step));
  // A lost or repeated row leaves a part of a base point at the end. The base points before it still show the layout.
  const tried = [...new Set([rows.length, ...whole])].flatMap((n) => layoutsFor(n, D).map((layout) => tryLayout(table, layout)));
  const best = tried.reduce<Tried>((most, next) => (next.fits > most.fits ? next : most), { fits: 0, misfit: null });

  if (best.misfit) {
    const { rows: [a, b], input } = best.misfit;
    const [low, high] = [rows[Math.min(a, b)] + 1, rows[Math.max(a, b)] + 1];

    return `Rows ${low} and ${high} have different values of ${inputNames[input]}. In a complete Sobol design they are equal.`;
  }

  const count = rows.length.toLocaleString("en");

  if (rows.length < MIN_BASE * steps[0]) return `A Sobol design with ${D} inputs needs at least ${MIN_BASE * steps[0]} rows here. There are ${count}.`;

  if (best.fits > 0 || whole.every((n) => n < rows.length)) {
    return `${count} rows are not a complete Sobol design. With ${D} inputs, each base point has ${steps[0]} or ${steps[1]} rows.`;
  }

  return "The rows do not repeat the values of each other in the order of a Sobol design.";
}
