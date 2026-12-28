/** How the rows of a table without a study were sampled: what the user said, what the rows show, and the design they are. */

import { useMemo } from "react";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import type { GeneratedDesign } from "@/site/model";
import type { RawSheet } from "@/tables/cells";
import type { Interpretation, Role } from "@/tables/interpret";
import { readSobolDesign, whyNoSobolDesign, type SobolReading } from "@/tables/sobolDesign";
import { findStepPattern, readInputs, type RowProblem, type TableData } from "@/tables/study";
import { independentRuns } from "./plan";

/** At random, as a Sobol design that the studio checks, or as another design that was made elsewhere. */
export type Sampling = "random" | "sobol" | "elsewhere";

interface Table {
  sheet: RawSheet | null;
  table: Interpretation | null;
  roles: Map<number, Role>;
  /** The columns can be read, and the table has no study. */
  readable: boolean;
  rowProblems: RowProblem[];
  /** The rows in use, with their results. */
  data: TableData | null;
  problem: ProblemSpec | null;
  /** What the user said. */
  chosen: Sampling | undefined;
}

function toDesign({ design, extraRows }: SobolReading, problem: ProblemSpec): GeneratedDesign {
  const nRuns = design.samples.length / design.nParams;

  return {
    method: "sobol", problem, samples: design.samples, nRuns, nParams: design.nParams, port: design,
    summary: [["base_n", String(design.baseN)], ["n_runs", String(nRuns - extraRows)]],
    notes: extraRows > 0 ? [`${extraRows.toLocaleString("en")} rows of this design are for second-order indices. Sobol does not use them here, and gives S1 and ST only.`] : [],
  };
}

/** The A and B rows of a design, as far as they have a result. */
function independentRows(data: TableData, design: GeneratedDesign, runs: number[]): TableData {
  const D = data.inputNames.length;
  const place = new Map(data.rows.map((row, i) => [row, i]));
  const kept = independentRuns(design).flatMap((run) => place.get(runs[run]) ?? []);
  const x = new Float64Array(kept.length * D);
  kept.forEach((at, i) => x.set(data.x.subarray(at * D, (at + 1) * D), i * D));

  return {
    inputNames: data.inputNames, x,
    rows: kept.map((at) => data.rows[at]),
    outputs: data.outputs.map((c) => ({ ...c, values: Float64Array.from(kept, (at) => c.values[at]) })),
  };
}

export function useSampling({ sheet, table, roles, readable, rowProblems, data, problem, chosen }: Table) {
  /** Every run with its inputs, also when its result is missing: a design needs all its rows. */
  const runs = useMemo(() => {
    if (!sheet || !table || !readable) return null;

    return rowProblems.length === 0 && data ? data : readInputs(sheet, table, roles, new Set(rowProblems.flatMap((p) => (p.inputsFit ? [] : [p.row]))));
  }, [sheet, table, roles, readable, rowProblems, data]);

  const reading = useMemo(() => (runs ? readSobolDesign(runs) : null), [runs]);
  /** The rows follow the pattern of a design for one method, and are not a complete Sobol design. */
  const pattern = useMemo(() => (runs && !reading ? findStepPattern(runs) : null), [runs, reading]);
  const sampling: Sampling = chosen ?? (reading ? "sobol" : pattern ? "elsewhere" : "random");
  const elsewhere = readable && (sampling === "elsewhere" || (sampling === "sobol" && !reading));

  /** Why the rows are not a Sobol design, when the user or the pattern asks. */
  const refusal = useMemo(() => (elsewhere && runs && !reading && (sampling === "sobol" || pattern) ? whyNoSobolDesign(runs) : null), [elsewhere, runs, reading, sampling, pattern]);

  const found = useMemo(() => (reading && problem && sampling === "sobol" ? toDesign(reading, problem) : null), [reading, problem, sampling]);
  const random = useMemo(() => (data && found && runs ? independentRows(data, found, runs.rows) : data), [data, found, runs]);

  return { reading, pattern, sampling, elsewhere, refusal, found, random, complete: data !== null && data.rows.length === runs?.rows.length };
}
