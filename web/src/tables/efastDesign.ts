/**
 * Read an eFAST design from the rows of a table that was sampled elsewhere.
 * Every input goes up and down along a triangle wave, and the size of the
 * design fixes how many times. A wrong yes would give wrong indices without a
 * word, so every value has to lie on its wave. The rows must be complete and
 * in their original order.
 */

import { frequencyPlan, minNPerCurve, type EfastDesign } from "@/jaxgsa/efast/sample";
import { normalCdf, type MarginalSpec } from "@/jaxgsa/sampling";
import type { Rows } from "./sobolDesign";

/** How far a value may lie from its wave, as a share of the height of the wave. Values with 4 digits stay below it. */
const TOLERANCE = 0.01;

interface Swing {
  strength: number;
  /** Where on the wave the values start. */
  phase: number;
}

/** The part of the values that goes up and down `cycles` times. */
function swing(values: Float64Array, cycles: number): Swing {
  const N = values.length;
  const mean = values.reduce((sum, v) => sum + v, 0) / N;
  let along = 0;
  let across = 0;

  for (let i = 0; i < N; i++) {
    const angle = (2 * Math.PI * cycles * i) / N;
    along += ((values[i] - mean) * Math.sin(angle) * 2) / N;
    across += ((values[i] - mean) * Math.cos(angle) * 2) / N;
  }

  return { strength: Math.hypot(along, across), phase: Math.atan2(across, along) };
}

/** How far each value lies from the triangle wave that fits best, as a share of the height of the wave. The fit can leave one value out. */
function distances(values: Float64Array, cycles: number, leftOut = -1): Float64Array {
  const N = values.length;
  const { strength, phase: start } = swing(values, cycles);
  const out = new Float64Array(N);
  let phase = start;
  let centre = values.reduce((sum, v) => sum + v, 0) / N;
  let height = (strength * Math.PI ** 2) / 4;

  // The first guess is close. Each pass moves the wave by the average of what is left, and a few passes are enough.
  for (let pass = 0; pass < 20; pass++) {
    let [left, leftAlong, along, leftSlope] = [0, 0, 0, 0];

    for (let i = 0; i < N; i++) {
      const angle = (2 * Math.PI * cycles * i) / N + phase;
      const turn = angle - 2 * Math.PI * Math.round(angle / (2 * Math.PI)); // -pi to pi
      const falls = Math.abs(turn) > Math.PI / 2;
      const place = (falls ? Math.sign(turn) * Math.PI - turn : turn) / Math.PI; // -0.5 to 0.5
      const rest = values[i] - centre - height * place;
      out[i] = Math.abs(rest / height);

      if (i === leftOut) continue;
      left += rest;
      leftAlong += rest * place;
      along += place ** 2;
      leftSlope += falls ? -rest : rest;
    }

    phase += (leftSlope * Math.PI) / (N * height);
    centre += left / N;
    height += leftAlong / along;
  }

  return out;
}

/** The values of one input along one curve. A normal input follows the wave only as a share of its distribution. */
function curveValues({ inputNames, x }: Rows, marginal: MarginalSpec | undefined, curve: number, N: number, input: number): Float64Array {
  const D = inputNames.length;

  return Float64Array.from({ length: N }, (_, i) => {
    const value = x[(curve * N + i) * D + input];

    return marginal?.kind === "gaussian" ? normalCdf((value - marginal.mean) / Math.sqrt(marginal.variance)) : value;
  });
}

/** The size of the design that this number of rows can be. The first input of the first curve shows M. */
function sizeOf(table: Rows, marginals: MarginalSpec[] | undefined): Pick<EfastDesign, "nPerCurve" | "M"> | null {
  const D = table.inputNames.length;
  const N = table.rows.length / D;

  if (D < 2 || !Number.isInteger(N) || N < minNPerCurve(D, 1)) return null;
  const first = curveValues(table, marginals?.[0], 0, N, 0);
  let best = { M: 1, strength: -1 };

  for (let M = 1; N >= minNPerCurve(D, M); M++) {
    const { strength } = swing(first, frequencyPlan(D, N, M).omega0);

    if (strength > best.strength) best = { M, strength };
  }

  return { nPerCurve: N, M: best.M };
}

/** The values of one input along one curve, which leave their wave. */
interface Misfit {
  curve: number;
  input: number;
  values: Float64Array;
  cycles: number;
}

/** A distance that is not a number does not fit. */
const fits = (distance: number) => distance <= TOLERANCE;

/** The first input that leaves its wave. In its own curve an input has the fastest wave. */
function findMisfit(table: Rows, marginals: MarginalSpec[] | undefined, { nPerCurve: N, M }: Pick<EfastDesign, "nPerCurve" | "M">): Misfit | null {
  const D = table.inputNames.length;
  const { omega0, omegaCompl } = frequencyPlan(D, N, M);

  for (let curve = 0; curve < D; curve++) {
    for (let input = 0; input < D; input++) {
      const values = curveValues(table, marginals?.[input], curve, N, input);
      const cycles = input === curve ? omega0 : omegaCompl[input < curve ? input : input - 1];

      if (!distances(values, cycles).every(fits)) return { curve, input, values, cycles };
    }
  }

  return null;
}

/** The eFAST design that these rows are, or null. Only normal inputs need their distribution. */
export function readEfastDesign(table: Rows, marginals?: MarginalSpec[]): EfastDesign | null {
  const size = sizeOf(table, marginals);

  return size && !findMisfit(table, marginals, size) ? { samples: table.x, nParams: table.inputNames.length, ...size } : null;
}

/** The place of the only value that leaves the wave, or -1. */
function findWrongValue({ values, cycles }: Misfit): number {
  const all = distances(values, cycles);
  const far = all.indexOf(all.reduce((most, d) => Math.max(most, d), 0));
  // One value far away also bends the first guess, so the middle value takes its place there.
  const middle = Float64Array.from(values).sort()[values.length >> 1];
  const calm = values.map((v, i) => (i === far ? middle : v));

  return distances(calm, cycles, far).every((d, i) => i === far || fits(d)) ? far : -1;
}

/** Why the rows are not an eFAST design. Call it only when `readEfastDesign` finds none. */
export function whyNoEfastDesign(table: Rows, marginals?: MarginalSpec[]): string {
  const { inputNames, rows } = table;
  const D = inputNames.length;

  if (D < 2) return "An eFAST design has at least 2 inputs.";
  const count = rows.length.toLocaleString("en");
  const least = D * minNPerCurve(D, 1);

  if (rows.length < least) return `An eFAST design with ${D} inputs needs at least ${least} rows. There are ${count}.`;
  const size = sizeOf(table, marginals);

  if (!size) return `${count} rows are not a complete eFAST design. It has one curve for each of the ${D} inputs, and all curves have the same number of rows.`;
  const misfit = findMisfit(table, marginals, size);

  if (!misfit) return "";
  const name = inputNames[misfit.input];
  const place = (at: number) => rows[misfit.curve * size.nPerCurve + at] + 1;
  const wrong = findWrongValue(misfit);

  if (wrong >= 0) return `The value of ${name} in row ${place(wrong)} does not fit. In an eFAST design, the values of each input go up and down evenly.`;

  return `In rows ${place(0)} to ${place(size.nPerCurve - 1)}, the values of ${name} do not go up and down evenly, as in an eFAST design.${marginals?.[misfit.input]?.kind === "gaussian" ? "" : " If this input has a normal distribution, set it in the header of its column."}`;
}
