/**
 * The whole A and B workflow without any interface. The three prototypes are
 * three views of this one hook.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import {
  analyzeCloud,
  analyzeGenerated,
  generateDesign,
  initEngine,
  type AnalysisResult,
  type DesignMethod,
  type GeneratedDesign,
  type GivenDataMethod,
} from "@/site/engine";
import { DEFAULT_DESIGN_FORM, designConfig, plannedRuns, type DesignForm } from "@/site/designForm";
import { downloadBlob, downloadText } from "@/site/download";
import type { RawTable } from "@/tables/cells";
import {
  findRecipe,
  resultsTable,
  resultsWorkbook,
  runTable,
  runWorkbook,
  toCsv,
  toWorkbook,
  type DesignRecipe,
} from "@/tables/exportTable";
import {
  guessRoles,
  interpretSheet,
  roundOutward,
  type DecimalMark,
  type Role,
} from "@/tables/interpret";
import { openFile } from "@/tables/openFile";
import { readText } from "@/tables/readText";
import {
  countOutside,
  findColumnProblems,
  findLinkedInputs,
  findRowProblems,
  matchRuns,
  readData,
  readRunOutputs,
} from "@/tables/study";
import { EXAMPLE_INPUTS, EXAMPLE_OUTPUT, exampleCsv, exampleReturn } from "./example";

export interface InputRow {
  name: string;
  low: string;
  high: string;
}

export interface Range {
  low: string;
  high: string;
}

export type Kind = "data" | "runs";

export const GIVEN_METHODS: GivenDataMethod[] = ["pce", "shapley", "borgonovo", "pawn"];

const PCE_ORDER = 3;

/** The sheet with the most rows is the likely one. Hidden sheets come last. */
function guessSheet(raw: RawTable): number {
  const size = raw.sheets.map((s) => (s.hidden ? 0 : interpretSheet(s).dataRows.length));

  return Math.max(0, size.indexOf(Math.max(...size)));
}

const RECIPE_KEY = "jaxgsa-studio-prototype:recipe";

export function useStudy() {
  const [ready, setReady] = useState(false);
  const [kind, setKind] = useState<Kind | null>(null);
  const [raw, setRaw] = useState<RawTable | null>(null);
  const [opening, setOpening] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sheetIndex, setSheetIndex] = useState(0);
  const [headerRow, setHeaderRow] = useState<number | null | undefined>(undefined);
  const [decimalMark, setDecimalMark] = useState<DecimalMark | undefined>(undefined);
  const [chosen, setChosen] = useState<ReadonlyMap<number, Role>>(new Map());
  const [leaveOut, setLeaveOut] = useState(false);
  const [orderAccepted, setOrderAccepted] = useState(false);
  const [ranges, setRanges] = useState<Record<string, Range>>({});
  const [confirmed, setConfirmed] = useState(false);

  const [inputs, setInputs] = useState<InputRow[]>([{ name: "", low: "", high: "" }]);
  const [outputName, setOutputName] = useState("");
  const [method, setMethod] = useState<DesignMethod | null>(null);
  const [form, setForm] = useState<DesignForm>(DEFAULT_DESIGN_FORM);
  const [recipe, setRecipe] = useState<DesignRecipe | null>(null);
  const [design, setDesign] = useState<GeneratedDesign | null>(null);

  const [results, setResults] = useState<AnalysisResult[]>([]);
  const [running, setRunning] = useState(false);
  const [methods, setMethods] = useState<GivenDataMethod[]>(GIVEN_METHODS);
  const openToken = useRef(0);
  const runToken = useRef(0);

  useEffect(() => {
    initEngine().then(
      () => setReady(true),
      (err) => setError(String(err)),
    );
  }, []);

  // ------------------------------------------------------------- the table

  const sheet = raw?.sheets[sheetIndex] ?? null;

  const table = useMemo(
    () => (sheet ? interpretSheet(sheet, { headerRow, decimalMark }) : null),
    [sheet, headerRow, decimalMark],
  );

  const guesses = useMemo(
    () => (sheet && table ? guessRoles(sheet, table, design ? { inputs: design.problem.names } : undefined) : new Map()),
    [sheet, table, design],
  );

  const roles = useMemo(
    () => new Map<number, Role>((table?.columns ?? []).map((c) => [c.index, chosen.get(c.index) ?? guesses.get(c.index)?.role ?? "ignore"])),
    [table, chosen, guesses],
  );

  const columnProblems = useMemo(
    () => (table ? findColumnProblems(table, roles) : []),
    [table, roles],
  );

  const rowProblems = useMemo(
    () => (sheet && table && !design && columnProblems.length === 0 ? findRowProblems(sheet, table, roles) : []),
    [sheet, table, roles, design, columnProblems],
  );

  const match = useMemo(
    () => (sheet && table && design ? matchRuns(sheet, table, roles, design) : null),
    [sheet, table, roles, design],
  );

  const data = useMemo(() => {
    if (!sheet || !table || design || columnProblems.length > 0) return null;

    if (rowProblems.length > 0 && !leaveOut) return null;
    const d = readData(sheet, table, roles, new Set(rowProblems.map((p) => p.row)));

    return d.rows.length > 0 ? d : null;
  }, [sheet, table, roles, design, columnProblems, rowProblems, leaveOut]);

  /** Inputs of the chosen table with the smallest and largest value seen. */
  const seen = useMemo(
    () =>
      (table?.columns ?? []).flatMap((c) =>
        roles.get(c.index) === "input" && c.kind === "number" ? [{ name: c.name, low: c.min, high: c.max }] : [],
      ),
    [table, roles],
  );

  const rangeOf = (name: string): Range => {
    const own = ranges[name];

    if (own) return own;
    const s = seen.find((c) => c.name === name);

    return s ? { low: String(s.low), high: String(s.high) } : { low: "", high: "" };
  };

  const rangeProblem = (name: string): string | null => {
    const r = rangeOf(name);
    const low = Number(r.low);
    const high = Number(r.high);

    if (r.low.trim() === "" || r.high.trim() === "" || !Number.isFinite(low) || !Number.isFinite(high)) {
      return "Enter two numbers.";
    }

    return low < high ? null : "The low value must be below the high value.";
  };

  const problem = useMemo((): ProblemSpec | null => {
    if (design) return design.problem;

    if (!data || data.inputNames.some((n) => rangeProblem(n) !== null)) return null;

    return {
      names: data.inputNames,
      marginals: data.inputNames.map((n) => ({ kind: "uniform", low: Number(rangeOf(n).low), high: Number(rangeOf(n).high) })),
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- rangeOf reads `ranges` and `seen`
  }, [design, data, ranges, seen]);

  const outside = useMemo(
    () =>
      data && problem && !design
        ? data.inputNames.flatMap((name, j) => {
            const m = problem.marginals[j];
            const n = m.kind === "uniform" ? countOutside(data, j, m.low, m.high) : 0;

            return n > 0 ? [{ name, n }] : [];
          })
        : [],
    [data, problem, design],
  );

  const linked = useMemo(() => (data ? findLinkedInputs(data) : []), [data]);

  // ------------------------------------------------------------ operations

  const clearTable = useCallback(() => {
    setRaw(null);
    setHeaderRow(undefined);
    setDecimalMark(undefined);
    setChosen(new Map());
    setLeaveOut(false);
    setOrderAccepted(false);
    setRanges({});
    setConfirmed(false);
    setError(null);
  }, []);

  const useTable = useCallback(
    (next: RawTable, current: GeneratedDesign | null) => {
      clearTable();
      setRaw(next);
      setSheetIndex(guessSheet(next));
      const found = current ? null : findRecipe(next);

      if (found) {
        setKind("runs");
        setRecipe(found);
        setDesign(generateDesign(found.method, found.problem, found.config));
      } else setKind(current ? "runs" : "data");
    },
    [clearTable],
  );

  const open = async (file: File | undefined) => {
    if (!file) return;
    const token = ++openToken.current;
    setOpening(file.name);
    setError(null);

    try {
      const next = await openFile(file);

      if (token === openToken.current) useTable(next, design);
    } catch (err) {
      if (token === openToken.current) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (token === openToken.current) setOpening(null);
    }
  };

  const paste = (text: string) => {
    try {
      useTable(readText(text, "Pasted table"), design);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const setRole = (index: number, role: Role) => {
    setChosen((m) => new Map(m).set(index, role));
    setConfirmed(false);
  };

  const setRange = (name: string, range: Range) => {
    setRanges((r) => ({ ...r, [name]: range }));
    setConfirmed(false);
  };

  const roundRanges = () => {
    setRanges(
      Object.fromEntries(
        seen.map((s) => {
          const r = roundOutward(s);

          return [s.name, { low: String(r.low), high: String(r.high) }];
        }),
      ),
    );
    setConfirmed(false);
  };

  // --------------------------------------------------------- the run table

  const inputProblem = ((): string | null => {
    const names = inputs.map((i) => i.name.trim());

    if (names.some((n) => n === "")) return "Give every input a name.";

    if (new Set(names).size !== names.length) return "Every input needs its own name.";

    const wrong = inputs.find(
      (i) => i.low.trim() === "" || i.high.trim() === "" || !(Number(i.low) < Number(i.high)),
    );

    return wrong ? `Give "${wrong.name}" a low value and a higher high value.` : null;
  })();

  const runsFor = (m: DesignMethod): number | null => plannedRuns(m, form, inputs.length);

  const createDesign = (): boolean => {
    if (!method || inputProblem) return false;

    try {
      const next: DesignRecipe = {
        method,
        config: designConfig(method, form, inputs.length),
        problem: {
          names: inputs.map((i) => i.name.trim()),
          marginals: inputs.map((i) => ({ kind: "uniform", low: Number(i.low), high: Number(i.high) })),
        },
        outputs: [outputName.trim() || "y"],
      };

      clearTable();
      setRecipe(next);
      setDesign(generateDesign(next.method, next.problem, next.config));

      try {
        localStorage.setItem(RECIPE_KEY, JSON.stringify(next));
      } catch {
        // Storage is blocked: the workbook still holds the settings.
      }

      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));

      return false;
    }
  };

  const downloadRuns = async (format: "xlsx" | "csv") => {
    if (!design || !recipe) return;

    if (format === "csv") downloadText("runs.csv", toCsv(runTable(design, recipe.outputs)), "text/csv");
    else downloadBlob("runs.xlsx", await toWorkbook(runWorkbook(design, recipe)));
  };

  // --------------------------------------------------------------- results

  const matchBlocked = match !== null && (match.errors.length > 0 || columnProblems.some((p) => p.includes("output")) || (match.how === "order" && !orderAccepted));

  /** Runs with a usable output. Fewer than all needs the user's word. */
  const usableRuns = useMemo(() => {
    if (!design || !match) return [];
    const gone = new Set(match.missing);

    return Array.from({ length: design.nRuns }, (_, i) => i).filter((i) => !gone.has(i));
  }, [design, match]);

  const canRun = design
    ? match !== null && !matchBlocked && usableRuns.length > 0 && (match.missing.length === 0 || leaveOut)
    : data !== null && problem !== null;

  useEffect(() => {
    const token = ++runToken.current;
    setResults([]);

    if (!ready || !canRun || !problem) {
      setRunning(false);

      return;
    }

    setRunning(true);

    const work = async () => {
      const done: AnalysisResult[] = [];

      try {
        const complete = design !== null && match?.missing.length === 0;
        const D = problem.names.length;

        const outputs =
          design && sheet && table && match
            ? readRunOutputs(sheet, table, roles, match, usableRuns)
            : (data?.outputs ?? []);

        const n = design ? usableRuns.length : (data?.rows.length ?? 0);
        const y = { columns: outputs, rowCount: n, label: "" };

        if (design && complete) done.push(await analyzeGenerated(design, y));
        else {
          const x = design
            ? Float64Array.from(usableRuns.flatMap((r) => Array.from(design.samples.subarray(r * D, (r + 1) * D))))
            : (data?.x ?? new Float64Array());

          for (const m of methods) {
            await new Promise((r) => setTimeout(r, 0));

            if (token !== runToken.current) return;
            done.push(analyzeCloud(m, problem, x, y, PCE_ORDER));
          }
        }

        if (token === runToken.current) setResults(done);
      } catch (err) {
        if (token === runToken.current) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (token === runToken.current) setRunning(false);
      }
    };

    const timer = setTimeout(() => void work(), 150);

    return () => clearTimeout(timer);
  }, [ready, canRun, problem, data, design, match, sheet, table, roles, usableRuns, methods]);

  const leftOut = design
    ? (match?.missing ?? []).map((id) => `Run ${id} has no usable output.`)
    : rowProblems.flatMap((p) => p.problems);

  const downloadResults = async (format: "xlsx" | "csv") => {
    if (!problem || results.length === 0) return;

    if (format === "csv") {
      downloadText("results.csv", toCsv(resultsTable(results)), "text/csv");

      return;
    }

    downloadBlob(
      "results.xlsx",
      await toWorkbook(
        resultsWorkbook(results, {
          source: `${raw?.source ?? ""}${raw && raw.sheets.length > 1 && sheet ? `, sheet ${sheet.name}` : ""}`,
          problem,
          rowsUsed: design ? usableRuns.length : (data?.rows.length ?? 0),
          leftOut,
          version: __JAXGSA_VERSION__,
        }),
      ),
    );
  };

  const reset = () => {
    openToken.current++;
    clearTable();
    setKind(null);
    setDesign(null);
    setRecipe(null);
    setMethod(null);
    setOpening(null);
    setInputs([{ name: "", low: "", high: "" }]);
    setOutputName("");
  };

  return {
    ready, kind, setKind, reset, error, opening,
    raw, sheet, sheetIndex, table, guesses, roles, columnProblems, rowProblems, seen, linked, outside, data, match, usableRuns,
    setSheet: (i: number) => {
      const keep = raw;
      clearTable();
      setRaw(keep);
      setSheetIndex(i);
    },
    setHeaderRow: (r: number | null) => {
      setHeaderRow(r);
      setChosen(new Map());
      setRanges({});
      setConfirmed(false);
    },
    setDecimalMark, setRole, open, paste, clearTable,
    leaveOut, setLeaveOut, orderAccepted, setOrderAccepted,
    rangeOf, rangeProblem, setRange, roundRanges, confirmed, setConfirmed,
    inputs, setInputs, outputName, setOutputName, method, setMethod, form, setForm, inputProblem, runsFor, recipe, design, createDesign, downloadRuns,
    editDesign: () => {
      clearTable();
      setDesign(null);
    },
    methods,
    toggleMethod: (m: GivenDataMethod) =>
      setMethods((list) => GIVEN_METHODS.filter((g) => (g === m ? !list.includes(g) : list.includes(g)))),
    results, running, leftOut, downloadResults, problem,
    loadExampleTable: () => {
      setDesign(null);
      useTable(readText(exampleCsv(), "lab-export.csv"), null);
    },
    loadExampleInputs: () => {
      setInputs(EXAMPLE_INPUTS);
      setOutputName(EXAMPLE_OUTPUT);
    },
    fillExample: () => {
      if (design) useTable(readText(exampleReturn(design), "runs-filled.csv"), design);
    },
  };
}

export type Study = ReturnType<typeof useStudy>;
