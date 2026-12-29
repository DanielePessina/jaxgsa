/**
 * From chosen columns to numbers the engine can use, plus the row matching
 * for a sampling design that was filled in elsewhere.
 */

import type { ProblemSpec } from "@/jaxgsa/sampling";
import { classifyYColumn, yColumnLabel, type YColumn } from "@/site/model";
import { cellText, isNumber, type RawSheet } from "./cells";
import { findColumn, matchName, readNumber, RUN_ID, type BadCell, type Interpretation, type Role, type TableColumn } from "./interpret";

export interface TableData {
  inputNames: string[];
  /** Row-major (N, D), one row per entry of `rows`. */
  x: Float64Array;
  outputs: YColumn[];
  /** The 0-based sheet row behind each data row. */
  rows: number[];
}

export interface RowProblem {
  row: number;
  problems: string[];
  /** The inputs can be used. Only a result is missing or not a number. */
  inputsFit: boolean;
}

/** True when a table may be the CSV of a sampling design: it has a `run_id` column. */
export const looksLikeDesignCsv = (table: Interpretation): boolean => table.columns.some((c) => matchName(c.name) === RUN_ID);

const columnsWith = (roles: Map<number, Role>, table: Interpretation, role: Role): TableColumn[] =>
  table.columns.filter((c) => roles.get(c.index) === role);

/** Rows that cannot be used with the chosen columns, with every reason. */
export function findRowProblems(
  sheet: RawSheet,
  table: Interpretation,
  roles: Map<number, Role>,
): RowProblem[] {
  const byRow = new Map<number, RowProblem>();

  const add = (row: number, text: string, inputsFit = false) => {
    const found = byRow.get(row);
    byRow.set(row, { row, problems: [...(found?.problems ?? []), text], inputsFit: inputsFit && (found?.inputsFit ?? true) });
  };

  const inData = new Set(table.dataRows);

  for (const r of sheet.raggedRows) {
    if (inData.has(r)) {
      add(r, `Row ${r + 1} has a different number of cells from the other rows, so values may be in the wrong column.`);
    }
  }

  for (const [row, label] of findSummaryRows(sheet, table)) add(row, `Row ${row + 1} looks like a summary ("${label}"), not a run.`);

  for (const c of table.columns) {
    const role = roles.get(c.index);

    if (role !== "input" && role !== "output") continue;

    for (const b of c.bad) add(b.row, describeBadCell(b, c.name), role === "output");
  }

  return [...byRow.values()].sort((a, b) => a.row - b.row);
}

const SUMMARY_RE =
  /^(?:mean|average|avg\.?|median|mode|sum|total|count|n|min(?:imum)?|max(?:imum)?|range|variance|var|sd|std\.?|std\.? ?dev\.?|st\.? ?dev\.?|standard deviation|rsd|cv|25 ?%|50 ?%|75 ?%|q[13]|mittelwert|moyenne|media)\s*:?$/i;

/**
 * Rows below the data that hold statistics ("Average", "Max"). Only rows at
 * the end count, with a label that no other row has: "max" can also be a level.
 */
function findSummaryRows(sheet: RawSheet, table: Interpretation): Map<number, string> {
  const out = new Map<number, string>();
  const seen = new Map<string, number>();
  const labels = (row: number) => sheet.rows[row].map((c) => cellText(c).trim()).filter((t) => SUMMARY_RE.test(t));

  for (const row of table.dataRows) for (const l of new Set(labels(row))) seen.set(l, (seen.get(l) ?? 0) + 1);

  for (let i = table.dataRows.length - 1; i >= 0; i--) {
    const row = table.dataRows[i];
    const label = labels(row).find((l) => seen.get(l) === 1);

    if (label === undefined) break;
    out.set(row, label);
  }

  return out;
}

function describeBadCell(bad: BadCell, column: string): string {
  return `${bad.address} (${column}) ${bad.problem}.`;
}

/** Problems with the choice of columns itself, in the order to fix them. */
export function findColumnProblems(
  table: Interpretation,
  roles: Map<number, Role>,
  /** A returned sampling design: the study says what the inputs are. */
  returned = false,
  /** Text files have the Decimals setting under Reading options. */
  canSetDecimals = true,
): string[] {
  const out: string[] = [];
  const inputs = columnsWith(roles, table, "input");
  const outputs = columnsWith(roles, table, "output");

  for (const c of [...inputs, ...outputs]) {
    if (c.decimalAmbiguous) {
      const action = canSetDecimals ? "Set Decimals under Reading options, or ignore the column." : "Ignore the column to continue.";
      out.push(
        `"${c.name}" mixes whole numbers such as "${c.decimalAmbiguous.whole}" with numbers such as "${c.decimalAmbiguous.point}", ` +
          `so the point can mean decimals or thousands. ${action}`,
      );
    }
  }

  if (!returned && inputs.length === 0) out.push("Choose at least one input column.");

  if (outputs.length === 0) out.push("Choose at least one output column.");

  if (returned && outputs.length > 0 && outputs.every((c) => c.kind === "empty")) {
    return ["The result column is still empty. Run your model once per row, write each result in that column, and add the table again."];
  }

  const unnamed = table.columns.slice(-2).filter((c) => c.name === `Column ${c.letter}` && ["input", "output"].includes(roles.get(c.index) ?? ""));

  if (table.headerRow !== null && unnamed.length === 2) {
    out.push("The last two columns have no name, so values may be in the wrong columns. Check the separators and the decimal mark in your file, or ignore these columns.");
  }

  const slices = new Map<string, string>();

  for (const c of outputs) {
    const { output, time } = classifyYColumn(c.name);
    const label = yColumnLabel(output, time);
    const twin = slices.get(label);

    if (twin !== undefined) out.push(`"${twin}" and "${c.name}" both mean ${output} at time ${time}. Ignore one of them.`);
    slices.set(label, c.name);
  }

  for (const c of returned ? outputs : [...inputs, ...outputs]) {
    if (c.kind !== "number") {
      out.push(`"${c.name}" does not hold numbers. The studio can only use plain numbers, without units, % signs or thousands marks. Correct your file, or ignore the column.`);
    } else if (c.constant) {
      out.push(`"${c.name}" has the same value in every row, so it cannot show an effect. Ignore it to continue.`);
    }
  }

  return out;
}

/** Columns that hold one value in all rows in use. */
export function findConstantColumns({ inputNames, x, outputs, rows }: TableData): string[] {
  const D = inputNames.length;

  return [
    ...inputNames.filter((_, j) => rows.every((_row, i) => x[i * D + j] === x[j])),
    ...outputs.filter((c) => c.values.every((v) => v === c.values[0])).map((c) => yColumnLabel(c.output, c.time)),
  ].map((name) => `"${name}" has the same value in every row, so it cannot show an effect. Ignore it to continue.`);
}

function readCell(sheet: RawSheet, table: Interpretation, row: number, column: number): number {
  const value = readNumber(sheet.rows[row][column], table.decimalMark);

  if (!isNumber(value)) throw new Error(`Row ${row + 1} ${value}.`);

  return value;
}

/** Read the input columns, leaving out `skip`. Throws on any unusable cell. */
export function readInputs(
  sheet: RawSheet,
  table: Interpretation,
  roles: Map<number, Role>,
  skip: ReadonlySet<number> = new Set(),
): Pick<TableData, "inputNames" | "x" | "rows"> {
  const inputs = columnsWith(roles, table, "input");
  const rows = table.dataRows.filter((r) => !skip.has(r));
  const x = new Float64Array(rows.length * inputs.length);

  rows.forEach((r, i) => inputs.forEach((c, j) => (x[i * inputs.length + j] = readCell(sheet, table, r, c.index))));

  return { inputNames: inputs.map((c) => c.name), x, rows };
}

/** Read the chosen columns, leaving out `skip`. Throws on any unusable cell. */
export function readData(
  sheet: RawSheet,
  table: Interpretation,
  roles: Map<number, Role>,
  skip: ReadonlySet<number> = new Set(),
): TableData {
  const inputs = readInputs(sheet, table, roles, skip);

  const columns = columnsWith(roles, table, "output").map((c) => ({
    ...classifyYColumn(c.name),
    values: Float64Array.from(inputs.rows, (r) => readCell(sheet, table, r, c.index)),
  }));

  const order = [...new Set(columns.map((c) => c.output))];

  columns.sort((a, b) => order.indexOf(a.output) - order.indexOf(b.output) || a.time - b.time);

  return { ...inputs, outputs: columns };
}

// ---------------------------------------------------------------------------
// Facts about the data that change how results read
// ---------------------------------------------------------------------------

/** Lowest and highest value of each input, over the rows in use only. */
export function inputExtents(data: TableData): { low: number; high: number }[] {
  const D = data.inputNames.length;
  const low = Array.from({ length: D }, () => Infinity);
  const high = Array.from({ length: D }, () => -Infinity);

  for (let i = 0; i < data.rows.length; i++) {
    for (let j = 0; j < D; j++) {
      const value = data.x[i * D + j];

      if (value < low[j]) low[j] = value;

      if (value > high[j]) high[j] = value;
    }
  }

  return low.map((lo, j) => ({ low: lo, high: high[j] }));
}

/** How many rows fall outside a stated range. */
export function countOutside(data: TableData, column: number, low: number, high: number): number {
  const D = data.inputNames.length;
  let n = 0;

  for (let i = column; i < data.x.length; i += D) if (data.x[i] < low || data.x[i] > high) n++;

  return n;
}

export interface LinkedPair {
  a: string;
  b: string;
  correlation: number;
}

/** Input pairs whose linear correlation is at least `threshold` in size. */
export function findLinkedInputs(data: TableData, threshold = 0.3): LinkedPair[] {
  const D = data.inputNames.length;
  const N = data.rows.length;

  if (N < 10) return [];

  const z = Array.from({ length: D }, (_, j) => {
    const col = Float64Array.from({ length: N }, (_, i) => data.x[i * D + j]);
    const mean = col.reduce((s, v) => s + v, 0) / N;
    const norm = Math.sqrt(col.reduce((s, v) => s + (v - mean) ** 2, 0));

    return col.map((v) => (norm === 0 ? 0 : (v - mean) / norm));
  });

  const out: LinkedPair[] = [];

  for (let a = 0; a < D; a++) {
    for (let b = a + 1; b < D; b++) {
      let r = 0;

      for (let i = 0; i < N; i++) r += z[a][i] * z[b][i];

      if (Math.abs(r) >= threshold) out.push({ a: data.inputNames[a], b: data.inputNames[b], correlation: r });
    }
  }

  return out.sort((p, q) => Math.abs(q.correlation) - Math.abs(p.correlation));
}

/** Rows that follow the pattern of a Saltelli or Morris design. */
export interface StepPattern {
  /** Rows in which exactly one input differs from the row above, or from the first row of their group. */
  steps: number;
  rows: number;
}

/**
 * Look for the pattern of a design that was made for one method. In a Saltelli or Morris design, most rows change one
 * input only, and each input takes its turn equally often. In a random sample or a Latin hypercube this happens by
 * chance only, when the inputs have few different values. In a grid it happens too, but mostly for the input that
 * changes fastest. The check reads the rows in the order of the table. It does not see a Kucherenko or eFAST design,
 * or a table that was sorted again.
 */
export function findStepPattern({ inputNames, x, rows }: Pick<TableData, "inputNames" | "x" | "rows">): StepPattern | null {
  const D = inputNames.length;
  const N = rows.length;

  if (D < 2 || N < 8) return null;

  /** The only input that differs between two rows, -1 for equal rows, or null when several differ. */
  const change = (a: number, b: number): number | null => {
    let only = -1;

    for (let j = 0; j < D; j++) {
      if (x[a * D + j] === x[b * D + j]) continue;

      if (only >= 0) return null;
      only = j;
    }

    return only;
  };

  const steps = Array.from({ length: D }, () => 0);
  let first = 0;

  for (let i = 1; i < N; i++) {
    const input = change(i - 1, i) ?? change(first, i);

    if (input === null) first = i;
    else if (input >= 0) steps[input]++;
  }

  const total = steps.reduce((sum, n) => sum + n, 0);
  const share = total / (N - 1);

  // Most tables end here.
  if (share <= 0.3 || Math.min(...steps) < total / D / 2) return null;

  // How often two rows in a random order differ in one input only.
  const same = inputNames.map((_, j) => {
    const counts = new Map<number, number>();

    for (let i = j; i < x.length; i += D) counts.set(x[i], (counts.get(x[i]) ?? 0) + 1);

    return [...counts.values()].reduce((sum, n) => sum + (n / N) ** 2, 0);
  });

  const chance = same.reduce((sum, p, j) => sum + same.reduce((q, other, k) => q * (k === j ? 1 - p : other), 1), 0);

  // Every row is compared with two others, so chance counts twice.
  return share > 0.3 + 2 * chance ? { steps: total, rows: N } : null;
}

// ---------------------------------------------------------------------------
// Matching a filled-in sampling design to the design it came from
// ---------------------------------------------------------------------------

export interface DesignRuns {
  problem: ProblemSpec;
  /** Row-major (nRuns, D); the row number is the run_id. */
  samples: Float64Array;
  nRuns: number;
}

export interface RunMatch {
  how: "run_id" | "inputs" | "order";
  /** `rowOfRun[id]` is the 0-based sheet row holding that run, or -1. */
  rowOfRun: Int32Array;
  /** Runs with no row at all, or a row without usable outputs. */
  missing: number[];
  /** Must be fixed: the rows cannot be trusted. */
  errors: string[];
  /** Worth knowing, but the match stands. */
  notes: string[];
}

/** An input may lose digits on the way (rounded in Excel), up to this part of its range. */
const INPUT_TOLERANCE = 1e-3;

/**
 * Find the row of every run. `run_id` decides when it is there. Without it
 * the input values identify the runs. Without either, only the row order is
 * left, and that match must be confirmed by the user.
 */
export function matchRuns(
  sheet: RawSheet,
  table: Interpretation,
  roles: Map<number, Role>,
  design: DesignRuns,
): RunMatch {
  const D = design.problem.names.length;
  const { nRuns } = design;
  const rowOfRun = new Int32Array(nRuns).fill(-1);
  const errors: string[] = [];
  const notes: string[] = [];
  const idColumn = table.columns.find((c) => matchName(c.name) === RUN_ID);
  const outputs = columnsWith(roles, table, "output");

  const inputColumns = design.problem.names.map((n) => findColumn(table.columns, n));

  const spans = design.problem.names.map((_, j) => {
    let low = Infinity;
    let high = -Infinity;

    for (let r = 0; r < nRuns; r++) {
      low = Math.min(low, design.samples[r * D + j]);
      high = Math.max(high, design.samples[r * D + j]);
    }

    return high - low;
  });

  const cell = (row: number, column: number) => readNumber(sheet.rows[row][column], table.decimalMark);

  const place = (id: number, row: number) => {
    if (rowOfRun[id] >= 0) {
      errors.push(`Run ${id} is in the table twice, in rows ${rowOfRun[id] + 1} and ${row + 1}. Keep one of them.`);
    } else rowOfRun[id] = row;
  };

  let how: RunMatch["how"];

  if (idColumn) {
    how = "run_id";

    for (const row of table.dataRows) {
      const id = cell(row, idColumn.index);

      if (!isNumber(id)) errors.push(`${idColumn.letter}${row + 1} (run_id) ${id}.`);
      else if (!Number.isInteger(id) || id < 0 || id >= nRuns) {
        errors.push(`${idColumn.letter}${row + 1} has run_id ${id}. This study has runs 0 to ${nRuns - 1}.`);
      } else place(id, row);
    }
  } else if (inputColumns.every((c) => c !== undefined)) {
    how = "inputs";
    const first = inputColumns[0]!;
    const order = Array.from({ length: nRuns }, (_, r) => r).sort((a, b) => design.samples[a * D] - design.samples[b * D]);
    const sorted = order.map((r) => design.samples[r * D]);

    for (const row of table.dataRows) {
      const values = inputColumns.map((c) => cell(row, c!.index));
      const lead = values[0];

      if (!values.every(isNumber) || !isNumber(lead)) {
        errors.push(`Row ${row + 1} has an input that is not a number, and there is no run_id column to match it by.`);
        continue;
      }

      const slack = spans[0] * INPUT_TOLERANCE;
      const hits: { run: number; distance: number }[] = [];

      for (let k = lowerBound(sorted, lead - slack); k < nRuns && sorted[k] <= lead + slack; k++) {
        const run = order[k];

        const distance = values.reduce<number>((worst, v, j) => {
          const gap = Math.abs(Number(v) - design.samples[run * D + j]);

          return Math.max(worst, spans[j] > 0 ? gap / spans[j] : gap);
        }, 0);

        if (distance <= INPUT_TOLERANCE) hits.push({ run, distance });
      }

      hits.sort((p, q) => p.distance - q.distance);

      if (hits.length === 0) {
        errors.push(`Row ${row + 1} does not match any run of this study (${first.name} = ${lead}).`);
      } else if (hits.length > 1 && hits[1].distance <= 3 * hits[0].distance) {
        errors.push(`Row ${row + 1} fits more than one run. Bring back the run_id column to tell them apart.`);
      } else place(hits[0].run, row);
    }

    notes.push("There is no run_id column, so rows were matched by their input values.");
  } else {
    how = "order";

    if (table.dataRows.length !== nRuns) {
      errors.push(
        `The table has ${table.dataRows.length} rows and no run_id column, but the study has ${nRuns} runs. ` +
          "Bring back the run_id column so rows can be matched.",
      );
    } else table.dataRows.forEach((row, i) => (rowOfRun[i] = row));
  }

  // The outputs belong to the inputs that were really run. Compare them.
  if (how === "run_id") {
    const changed: string[] = [];
    let changedRuns = 0;

    for (let id = 0; id < nRuns; id++) {
      const row = rowOfRun[id];

      if (row < 0) continue;

      const wrong = inputColumns.flatMap((c, j) => {
        if (!c) return [];
        const got = cell(row, c.index);
        const want = design.samples[id * D + j];

        return isNumber(got) && Math.abs(got - want) <= spans[j] * INPUT_TOLERANCE
          ? []
          : [`${c.letter}${row + 1} (${c.name}) ${isNumber(got) ? `is ${got}` : got}, but run ${id} asked for ${Number(want.toPrecision(6))}`];
      });

      if (wrong.length > 0) {
        changedRuns++;

        if (changed.length < 5) changed.push(wrong[0]);
      }
    }

    if (changedRuns > 0) {
      errors.push(
        `${changedRuns} run${changedRuns === 1 ? " has" : "s have"} different inputs from the study. ${changed[0]}. ` +
          "The outputs must come from the inputs in the sampling design.",
        ...changed.slice(1).map((t) => `${t}.`),
      );
    }
  }

  // A stray delimiter moves values into the wrong column.
  const used = new Set(rowOfRun);

  for (const row of sheet.raggedRows) {
    if (used.has(row)) errors.push(`Row ${row + 1} has a different number of cells from the other rows, so values may be in the wrong column.`);
  }

  const missing: number[] = [];

  for (let id = 0; id < nRuns; id++) {
    const row = rowOfRun[id];

    if (row < 0 || outputs.some((c) => !isNumber(cell(row, c.index)))) missing.push(id);
  }

  return { how, rowOfRun, missing, errors, notes };
}

/** What a returned table lacks. The match can stand, but the user should know. */
export function findMissingColumns(table: Interpretation, inputs: string[], outputs: string[], how: RunMatch["how"]): string[] {
  const absent = (names: string[]) => names.flatMap((n) => (findColumn(table.columns, n) ? [] : [`"${n}"`]));
  const list = (names: string[]) => (names.length > 5 ? `${names.slice(0, 5).join(", ")} and ${names.length - 5} more` : names.join(", "));
  const [noInput, noOutput] = [absent(inputs), absent(outputs)];
  const out: string[] = [];

  if (how === "run_id" && noInput.length > 0) {
    out.push(`The table does not hold ${list(noInput)}, so the studio cannot check that your model ran with the planned values.`);
  }

  if (noOutput.length > 0) out.push(`Your study also has the result ${list(noOutput)}, which is not in this table.`);

  return out;
}

function lowerBound(sorted: number[], value: number): number {
  let lo = 0;
  let hi = sorted.length;

  while (lo < hi) {
    const mid = (lo + hi) >> 1;

    if (sorted[mid] < value) lo = mid + 1;
    else hi = mid;
  }

  return lo;
}

/** Outputs in run order for the runs in `runs`. Call it only without errors. */
export function readRunOutputs(
  sheet: RawSheet,
  table: Interpretation,
  roles: Map<number, Role>,
  match: RunMatch,
  runs: number[],
): YColumn[] {
  return columnsWith(roles, table, "output").map((c) => ({
    ...classifyYColumn(c.name),
    values: Float64Array.from(runs, (id) => {
      const value = readNumber(sheet.rows[match.rowOfRun[id]]?.[c.index], table.decimalMark);

      if (!isNumber(value)) throw new Error(`Run ${id} ${value}.`);

      return value;
    }),
  }));
}
