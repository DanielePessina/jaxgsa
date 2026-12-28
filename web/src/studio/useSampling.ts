/** How the rows of a table without a study were sampled: what the user said, what the rows show, and the design they are. */

import { useMemo } from "react";
import type { EfastDesign } from "@/jaxgsa/efast/sample";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { EFAST_NO_INTERVAL } from "@/site/analysisGuards";
import type { GeneratedDesign } from "@/site/model";
import type { RawSheet } from "@/tables/cells";
import { readEfastDesign, whyNoEfastDesign } from "@/tables/efastDesign";
import type { Interpretation, Role } from "@/tables/interpret";
import { readSobolDesign, whyNoSobolDesign, type SobolReading } from "@/tables/sobolDesign";
import { findStepPattern, readInputs, type RowProblem, type TableData } from "@/tables/study";
import { independentRuns } from "./plan";

/** The designs that the studio can read from the rows. */
export type ReadDesign = ({ method: "sobol" } & SobolReading) | { method: "efast"; design: EfastDesign };

/** At random, as a design that the studio checks, or as another design that was made elsewhere. */
export type Sampling = "random" | ReadDesign["method"] | "elsewhere";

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

function toDesign(reading: ReadDesign, problem: ProblemSpec): GeneratedDesign {
  const nRuns = reading.design.samples.length / reading.design.nParams;

  if (reading.method === "efast") {
    const { design } = reading;

    return {
      method: "efast", problem, samples: design.samples, nRuns, nParams: design.nParams, port: design,
      summary: [["n_per_curve", String(design.nPerCurve)], ["M", String(design.M)], ["n_runs", String(nRuns)]],
      notes: [EFAST_NO_INTERVAL],
    };
  }

  const { design, extraRows } = reading;

  return {
    method: "sobol", problem, samples: design.samples, nRuns, nParams: design.nParams, port: design,
    summary: [["base_n", String(design.baseN)], ["n_runs", String(nRuns - extraRows)]],
    notes: extraRows > 0 ? [`${extraRows.toLocaleString("en")} rows of this design are for second-order indices. Sobol does not use them here, and gives S1 and ST only.`] : [],
  };
}

/** The A and B rows of a Sobol design, as far as they have a result. An eFAST design has no such rows. */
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

  const sobol = useMemo(() => (runs ? readSobolDesign(runs) : null), [runs]);
  const marginals = problem?.marginals;
  const efast = useMemo(() => (runs && !sobol ? readEfastDesign(runs, marginals) : null), [runs, sobol, marginals]);
  const reading = useMemo((): ReadDesign | null => (sobol ? { method: "sobol", ...sobol } : efast && { method: "efast", design: efast }), [sobol, efast]);
  /** The rows follow the pattern of a design for one method, and the studio cannot read it. */
  const pattern = useMemo(() => (runs && !reading ? findStepPattern(runs) : null), [runs, reading]);
  const sampling: Sampling = chosen ?? reading?.method ?? (pattern ? "elsewhere" : "random");
  const fits = reading?.method === sampling;
  const elsewhere = readable && sampling !== "random" && !fits;

  /** Why the rows are not the design that the user names, or not a Sobol design when they have the pattern. */
  const refusal = useMemo(() => {
    if (!elsewhere || !runs) return null;

    if (sampling === "efast") return whyNoEfastDesign(runs, marginals);

    return sampling === "sobol" || pattern ? whyNoSobolDesign(runs) : null;
  }, [elsewhere, runs, sampling, pattern, marginals]);

  const found = useMemo(() => (fits && reading && problem ? toDesign(reading, problem) : null), [fits, reading, problem]);
  const random = useMemo(() => (data && found && runs ? independentRows(data, found, runs.rows) : data), [data, found, runs]);

  return { reading, fits, pattern, sampling, elsewhere, refusal, found, random, complete: data !== null && data.rows.length === runs?.rows.length };
}
