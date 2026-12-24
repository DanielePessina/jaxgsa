/**
 * Tables the user takes away: the run table to fill in, and the results.
 *
 * Text can come from an uploaded file, so it can look like a formula
 * ("=HYPERLINK(...)"). In .xlsx every text cell is written as a string, which
 * Excel never runs. CSV has no types, so such text gets a leading quote.
 */

import type { ProblemSpec } from "@/jaxgsa/sampling";
import { yColumnLabel, type AnalysisResult, type DesignConfig, type DesignMethod, type GeneratedDesign, type TimedResult } from "@/site/model";
import { isText } from "./cells";
import { RUN_ID } from "./interpret";

export type OutCell = string | number | null;

export interface OutSheet {
  name: string;
  rows: OutCell[][];
}

const DANGEROUS_RE = /^[=+\-@\t\r\n\uFF1D\uFF0B\uFF0D\uFF20]/;

/** One CSV cell: numbers as they are, text quoted and made harmless. */
export function csvCell(cell: OutCell): string {
  if (cell === null) return "";

  if (!isText(cell)) return String(cell);
  const safe = DANGEROUS_RE.test(cell) ? `'${cell}` : cell;

  return /[",;\t\r\n]/.test(safe) || safe !== safe.trim() ? `"${safe.replaceAll('"', '""')}"` : safe;
}

/** CSV with a byte order mark, so Excel reads "°C" and accents correctly. */
export function toCsv(rows: OutCell[][]): string {
  return `\uFEFF${rows.map((r) => r.map(csvCell).join(",")).join("\r\n")}\r\n`;
}

/** Excel sheet names: at most 31 characters, without []:*?/\ */
function sheetName(name: string): string {
  return name.replace(/[[\]:*?/\\]/g, " ").slice(0, 31);
}

export async function toWorkbook(sheets: OutSheet[]): Promise<Blob> {
  const { writeXlsx } = await import("hucre/xlsx");

  const bytes = await writeXlsx({
    sheets: sheets.map((s) => ({
      name: sheetName(s.name),
      rows: s.rows,
      freezePane: { rows: 1 },
      columns: (s.rows[0] ?? []).map((_, c) => ({
        width: Math.min(
          60,
          Math.max(10, ...s.rows.slice(0, 20).map((r) => String(r[c] ?? "").slice(0, 60).length + 2)),
        ),
      })),
    })),
  });

  return new Blob([new Uint8Array(bytes)], {
    type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  });
}

// ---------------------------------------------------------------------------
// The run table
// ---------------------------------------------------------------------------

/** Everything needed to make the same design again. */
export interface DesignRecipe {
  method: DesignMethod;
  config: DesignConfig;
  problem: ProblemSpec;
  outputs: string[];
}

export const RECIPE_LABEL = "Study settings (do not edit)";

/** Excel's limit for one cell. */
export const MAX_CELL_TEXT = 32_767;

/** `run_id`, the inputs, and one empty column per output. */
export function runTable(design: GeneratedDesign, outputs: string[], runs?: number[]): OutCell[][] {
  const D = design.nParams;
  const ids = runs ?? Array.from({ length: design.nRuns }, (_, r) => r);

  return [
    [RUN_ID, ...design.problem.names, ...outputs],
    ...ids.map((r) => [
      r,
      ...Array.from(design.samples.subarray(r * D, (r + 1) * D)),
      ...outputs.map(() => null),
    ]),
  ];
}

function rangeRows(problem: ProblemSpec): OutCell[][] {
  return problem.names.map((name, j) => {
    const m = problem.marginals[j];

    switch (m.kind) {
      case "uniform":
        return [name, "uniform", m.low, m.high];
      case "gaussian":
        return [name, `normal, mean ${m.mean}, variance ${m.variance}`, m.low ?? null, m.high ?? null];
      case "categorical":
        return [name, "categorical", null, null];
    }
  });
}

/** Sheets of the run-table workbook. The second one lets the studio reopen the study. */
export function runWorkbook(design: GeneratedDesign, recipe: DesignRecipe, runs?: number[]): OutSheet[] {
  const settings = JSON.stringify({ app: "jaxgsa-studio", version: 1, ...recipe });

  const about: OutCell[][] = [
    ["jaxgsa studio run table", null],
    ["What to do", `Run your model once per row of the "Runs" sheet. Write each result in the same row.`],
    ["Keep", "Keep the run_id column. You can sort the rows, add columns and add notes."],
    ["Method", design.method],
    ...design.summary.map(([k, v]): OutCell[] => [k, v]),
    [],
    ["Input", "Distribution", "Low", "High"],
    ...rangeRows(design.problem),
  ];

  if (settings.length <= MAX_CELL_TEXT) about.push([], [RECIPE_LABEL, settings]);

  return [
    { name: "Runs", rows: runTable(design, recipe.outputs, runs) },
    { name: "About", rows: about },
  ];
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

export interface ResultsContext {
  /** Where the numbers came from, for example "campaign.xlsx, sheet Runs". */
  source: string;
  problem: ProblemSpec;
  rowsUsed: number;
  /** One line per row that was left out, with the reason. */
  leftOut: string[];
  /** The jaxgsa version the studio mirrors. */
  version: string;
  /** The rows that were used, with a header row. */
  data: OutCell[][];
}

/** Larger tables are not copied into the results, so the download stays quick. */
const MAX_DATA_CELLS = 500_000;

const RESULTS_HEADER = ["method", "output", "time", "input"];

function resultRows(result: AnalysisResult): OutCell[][] {
  return result.slices.flatMap((s) =>
    result.parameters.map((p, i) => [
      result.method,
      s.output,
      s.time,
      p,
      ...s.columns.map((c) => (Number.isFinite(c.values[i]) ? c.values[i] : "not available")),
    ]),
  );
}

/** One tidy table: one row per method, output, input and index. */
export function resultsTable(results: TimedResult[]): OutCell[][] {
  return [
    [...RESULTS_HEADER, "index", "value", "engine"],
    ...results.flatMap((r) =>
      r.slices.flatMap((s) =>
        r.parameters.flatMap((p, i) =>
          s.columns.map((c): OutCell[] => [
            r.method,
            s.output,
            s.time,
            p,
            c.label,
            Number.isFinite(c.values[i]) ? c.values[i] : "not available",
            r.engine,
          ]),
        ),
      ),
    ),
  ];
}

/** One sheet per method, an "About" sheet with the settings, and the rows that were used. */
export function resultsWorkbook(results: TimedResult[], context: ResultsContext): OutSheet[] {
  const settings = (r: AnalysisResult) =>
    Object.entries(r.settings)
      .map(([k, v]) => `${k}: ${String(v)}`)
      .join(", ");

  const withData = context.data.length * (context.data[0]?.length ?? 0) <= MAX_DATA_CELLS;

  return [
    ...results.map((r) => ({
      name: r.method,
      rows: [[...RESULTS_HEADER, ...(r.slices[0]?.columns.map((c) => c.label) ?? [])], ...resultRows(r)],
    })),
    {
      name: "About",
      rows: [
        ["Made with", `jaxgsa studio (jaxgsa ${context.version})`],
        ["Data", context.source],
        ["Rows used", context.rowsUsed],
        ["Rows left out", context.leftOut.length],
        ...(withData ? [] : [["Rows used as numbers", "Not included, because the table is large."]]),
        ...context.leftOut.map((t): OutCell[] => [null, t]),
        [],
        ["Input", "Distribution", "Low", "High"],
        ...rangeRows(context.problem),
        [],
        ...results.flatMap((r): OutCell[][] => [
          [r.method, settings(r) || "default settings"],
          ["engine", r.engine],
          ["calculation time in seconds", r.milliseconds / 1000],
          ...(r.warnings ?? []).map((w): OutCell[] => ["warning", w]),
          ...r.slices.flatMap((s): OutCell[][] =>
            s.fit
              ? [["fit", `${yColumnLabel(s.output, s.time)}: explained variance ${s.fit.explainedVariance}, CV RMSE ${s.fit.cvRmse}`]]
              : [],
          ),
        ]),
      ],
    },
    ...(withData ? [{ name: "Data", rows: context.data }] : []),
  ];
}
