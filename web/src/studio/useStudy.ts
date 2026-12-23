/**
 * The state of the studio: one table, what its columns mean, and the results.
 *
 * Two ways in share it. "data": a table that already holds inputs and
 * outputs. "runs": a design made here, taken away, and brought back filled in.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { MarginalSpec, ProblemSpec } from "@/jaxgsa/sampling";
import { parseOrder } from "@/site/analysisGuards";
import {
  DEFAULT_DESIGN_FORM,
  designConfig,
  designFormErrors,
  mergeStoredForm,
  plannedRuns,
  type DesignForm,
  type StoredForm,
} from "@/site/designForm";
import { downloadBlob, downloadText } from "@/site/download";
import { yColumnLabel, type AnalysisResult, type DesignMethod, type GeneratedDesign } from "@/site/model";
import { blankRow, isProblemRows, rowsFromProblem, rowToSpec, type ProblemRow } from "@/site/problemRows";
import { usePersistentState } from "@/site/session";
import type { RawTable } from "@/tables/cells";
import {
  checkRecipe,
  findRecipe,
  resultsTable,
  resultsWorkbook,
  runTable,
  runWorkbook,
  toCsv,
  toWorkbook,
  type DesignRecipe,
  type OutCell,
} from "@/tables/exportTable";
import {
  guessRoles,
  interpretSheet,
  matchName,
  roundOutward,
  RUN_ID,
  type Interpretation,
  type DecimalMark,
  type Role,
} from "@/tables/interpret";
import { openFile, openText } from "@/tables/openFile";
import { readText } from "@/tables/readText";
import {
  countOutside,
  findColumnProblems,
  findLinkedInputs,
  findMissingColumns,
  findRowProblems,
  matchRuns,
  readData,
  readRunOutputs,
  type TableData,
} from "@/tables/study";
import { exampleTable, EXAMPLES, filledRunTable, type Example } from "./examples";
import { DESIGN_METHODS, GIVEN_METHODS, type MethodKey } from "./methodFacts";
import type { Progress, Engine } from "./engineApi";

export type Kind = "data" | "runs";

/** A study: what was asked for, and the runs made from it. */
interface Made {
  recipe: DesignRecipe;
  design: GeneratedDesign;
}

/** The distribution fields of a row, without its name. */
export type InputRange = Omit<ProblemRow, "name">;

const EMPTY_ROLES: ReadonlyMap<number, Role> = new Map();

const message = (err: Error | string) => (err instanceof Error ? err.message : err);

/** The visible sheet with the most rows is the likely one. */
function guessSheet(raw: RawTable): number {
  const size = raw.sheets.map((s) => (s.hidden ? 0 : interpretSheet(s).dataRows.length));

  return Math.max(0, size.indexOf(Math.max(...size)));
}

const columnKey = (t: Interpretation) => JSON.stringify(t.columns.map((c) => [c.index, c.name]));

/** Turn range fields into a marginal, or say what is wrong with them. */
export function readRange(range: InputRange): { spec: MarginalSpec | null; error: string | null } {
  return rowToSpec(range);
}

/** What stops the study form from making a run table, or null. */
export function studyFormProblem(inputs: ProblemRow[], outputs: string[]): string | null {
  const names = [...inputs.map((i) => i.name), ...outputs].map(matchName);

  if (names.some((n) => n === "")) return "Give every input and every result a name.";
  const twice = names.findIndex((n, i) => names.indexOf(n) !== i);

  if (twice >= 0) return `"${names[twice]}" is used twice. Every input and result needs its own name.`;

  if (names.includes(RUN_ID)) return `"${RUN_ID}" is reserved for the run numbers.`;

  for (const i of inputs) {
    const { error } = readRange(i);

    if (error) return `${i.name}: ${error}.`;
  }

  return null;
}

const isTextList = (v: string[] | null): v is string[] =>
  Array.isArray(v) && v.length > 0 && v.every((t) => Object.prototype.toString.call(t) === "[object String]");

/** True when a study is exactly the one of an example, so its model can fill the table. */
export function matchesExample(e: Example, recipe: DesignRecipe | null): boolean {
  const key = (names: string[], specs: (MarginalSpec | null)[], outputs: string[]) =>
    JSON.stringify([names, specs, outputs]);

  return (
    recipe !== null &&
    key(recipe.problem.names, recipe.problem.marginals, recipe.outputs) ===
      key(e.inputs.map((i) => i.name), e.inputs.map((i) => readRange(i).spec), [e.output])
  );
}

function hasTruncatedNormal(problem: ProblemSpec | null): boolean {
  return problem?.marginals.some((m) => m.kind === "gaussian" && (m.low !== undefined || m.high !== undefined)) ?? false;
}

export function useStudy(engine: Engine) {
  const [kind, setKind] = useState<Kind | null>(null);
  const [error, setError] = useState<string | null>(null);

  const designMethods = DESIGN_METHODS.filter((m) => engine.methods.includes(m));
  const givenMethods = GIVEN_METHODS.filter((m) => engine.methods.includes(m));

  // The table and how it is read.
  const [raw, setRaw] = useState<RawTable | null>(null);
  const [opening, setOpening] = useState<string | null>(null);
  const [sheetIndex, setSheetIndex] = useState(0);
  const [headerRow, setHeaderRowState] = useState<number | null | undefined>(undefined);
  const [decimalMark, setDecimalMarkState] = useState<DecimalMark | undefined>(undefined);
  const [chosen, setChosen] = useState(EMPTY_ROLES);
  const [ranges, setRanges] = useState<ReadonlyMap<string, InputRange>>(new Map());

  // What the user agreed to. Any change to the data takes it back.
  const [confirmed, setConfirmed] = useState(false);
  const [leaveOut, setLeaveOutState] = useState(false);
  const [orderAccepted, setOrderAcceptedState] = useState(false);

  // The study form, kept between visits.
  const [storedInputs, setInputs] = usePersistentState<ProblemRow[]>("study-inputs", [blankRow()]);
  const [storedOutputs, setOutputs] = usePersistentState<string[]>("study-outputs", [""]);
  const [storedMethod, setMethod] = usePersistentState<DesignMethod | null>("study-method", null);
  const [storedForm, setStoredForm] = usePersistentState<StoredForm>("study-size", DEFAULT_DESIGN_FORM);
  const [storedRecipe, setStoredRecipe] = usePersistentState<DesignRecipe | null>("study-recipe", null);
  const [made, setMade] = useState<Made | null>(null);
  const design = made?.design ?? null;
  const recipe = made?.recipe ?? null;
  /** The same study, for code that waited and holds an older render. */
  const latest = useRef<Made | null>(null);
  /** The study being made, and whether a file asked for it. */
  const pending = useRef<{ byFile: boolean; done: Promise<Made | null> } | null>(null);
  const [making, setMaking] = useState(false);
  const [filledByExample, setFilledByExample] = useState(false);

  // Methods and results.
  const [storedOrder, setOrder] = usePersistentState("pce-order", "3");
  const order = String(storedOrder);
  const [picked, setPicked] = usePersistentState<MethodKey[]>("methods", [...GIVEN_METHODS]);
  const [results, setResults] = useState<AnalysisResult[]>([]);
  const [progress, setProgress] = useState<Progress | null>(null);
  /** Marks the current computation; older ones are dropped. */
  const token = useRef(0);
  /** The same for files being opened. */
  const opens = useRef(0);

  // Storage can hold anything, so every stored value is checked before use.
  const inputs = isProblemRows(storedInputs) ? storedInputs : [blankRow()];
  const outputs = isTextList(storedOutputs) ? storedOutputs : [""];
  const method = designMethods.find((m) => m === storedMethod) ?? null;
  const form = mergeStoredForm(storedForm);
  const savedRecipe = useMemo(() => (storedRecipe ? checkRecipe(storedRecipe) : null), [storedRecipe]);

  const example = useMemo(() => EXAMPLES.find((e) => matchesExample(e, recipe)) ?? null, [recipe]);

  // ------------------------------------------------------- reading the table

  const sheet = raw?.sheets[sheetIndex] ?? null;

  const table = useMemo(
    () => (sheet ? interpretSheet(sheet, { headerRow, decimalMark }) : null),
    [sheet, headerRow, decimalMark],
  );

  const guesses = useMemo(
    () =>
      sheet && table
        ? guessRoles(sheet, table, design ? { inputs: design.problem.names, outputs: recipe?.outputs ?? [] } : undefined)
        : null,
    [sheet, table, design, recipe],
  );

  const roles = useMemo(
    () =>
      new Map<number, Role>(
        (table?.columns ?? []).map((c) => [c.index, chosen.get(c.index) ?? guesses?.get(c.index)?.role ?? "ignore"]),
      ),
    [table, chosen, guesses],
  );

  const columnProblems = useMemo(
    () => (table ? findColumnProblems(table, roles, design !== null) : []),
    [table, roles, design],
  );

  const unfilled = useMemo(
    () => (table?.columns ?? []).every((c) => roles.get(c.index) !== "output" || c.numbers === 0),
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

  /** Guesses that need a look. A role the user set is no longer a guess. */
  const doubts = useMemo(
    () => [
      ...(table?.columns ?? []).flatMap((c) => {
        const doubt = guesses?.get(c.index)?.doubt;

        return doubt !== undefined && !chosen.has(c.index) ? [doubt] : [];
      }),
      ...(table && design && match ? findMissingColumns(table, design.problem.names, recipe?.outputs ?? [], match.how) : []),
    ],
    [table, guesses, chosen, design, match, recipe],
  );

  const data = useMemo((): TableData | null => {
    if (!sheet || !table || design || columnProblems.length > 0) return null;

    if (rowProblems.length > 0 && !leaveOut) return null;
    const d = readData(sheet, table, roles, new Set(rowProblems.map((p) => p.row)));

    return d.rows.length > 0 ? d : null;
  }, [sheet, table, roles, design, columnProblems, rowProblems, leaveOut]);

  /** Every input column with its range: the user's, or the lowest and highest value seen. */
  const inputRanges = useMemo(
    () =>
      (table?.columns ?? []).flatMap((c) => {
        if (design || roles.get(c.index) !== "input" || c.kind !== "number") return [];
        const seen = { low: c.min, high: c.max };
        const own = ranges.get(c.name);
        const range = own ?? { ...blankRow(), low: String(c.min), high: String(c.max) };

        return [{ name: c.name, index: c.index, seen, range, guessed: own === undefined, ...readRange(range) }];
      }),
    [table, roles, ranges, design],
  );

  const problem = useMemo((): ProblemSpec | null => {
    if (design) return design.problem;

    if (!data) return null;
    const marginals = inputRanges.flatMap((r) => (r.spec ? [r.spec] : []));

    return marginals.length === data.inputNames.length ? { names: data.inputNames, marginals } : null;
  }, [design, data, inputRanges]);

  const outside = useMemo(() => {
    if (!data || !problem || design) return [];

    return problem.marginals.flatMap((m, j) => {
      if (m.kind === "categorical") return [];
      const rows = countOutside(data, j, m.low ?? -Infinity, m.high ?? Infinity);

      return rows > 0 ? [{ name: problem.names[j], rows }] : [];
    });
  }, [data, problem, design]);

  const linked = useMemo(() => (data ? findLinkedInputs(data) : []), [data]);

  /** Runs of the design with a usable output. */
  const usableRuns = useMemo(() => {
    if (!design || !match) return [];
    const gone = new Set(match.missing);

    return Array.from({ length: design.nRuns }, (_, i) => i).filter((i) => !gone.has(i));
  }, [design, match]);

  const complete = design !== null && match !== null && match.missing.length === 0;

  // ---------------------------------------------------------------- methods

  /** Why a method cannot run on this table, or null. */
  const unavailable = (m: MethodKey): string | null => {
    const own = DESIGN_METHODS.find((d) => d === m);

    if (own) {
      if (design?.method !== own) return "needs its own run table";

      return complete ? null : "needs every run";
    }

    if ((m === "pce" || m === "shapley") && hasTruncatedNormal(problem)) {
      return "not available here for a normal distribution with limits";
    }

    return null;
  };

  // A complete run table starts with the method it was made for.
  const [extra, setExtra] = useState<MethodKey[]>([]);

  const wanted: MethodKey[] = complete && design ? [design.method, ...extra] : Array.isArray(picked) ? picked : [...GIVEN_METHODS];

  const methods = engine.methods.filter((m) => wanted.includes(m) && unavailable(m) === null);

  const usesOrder = methods.includes("pce") || methods.includes("shapley");
  const parsedOrder = parseOrder(order);
  const orderError = usesOrder && !parsedOrder.ok ? parsedOrder.message : null;

  // ----------------------------------------------------------- invalidation

  /** Stop any work and drop the results. Call it on every change to the data. */
  const drop = useCallback(() => {
    token.current++;
    engine.cancel();
    setProgress(null);
    setResults([]);
    setError(null);
  }, [engine]);

  const clearTable = useCallback(() => {
    drop();
    opens.current++;
    setOpening(null);
    setMaking(false);
    setRaw(null);
    setSheetIndex(0);
    setHeaderRowState(undefined);
    setDecimalMarkState(undefined);
    setChosen(EMPTY_ROLES);
    setRanges(new Map());
    setConfirmed(false);
    setLeaveOutState(false);
    setOrderAcceptedState(false);
    setFilledByExample(false);
  }, [drop]);

  useEffect(() => () => engine.cancel(), [engine]);

  // --------------------------------------------------------------- the design

  const setStudy = (next: Made | null) => {
    latest.current = next;
    setMade(next);
  };

  const make = (next: DesignRecipe, byFile = false): Promise<Made | null> => {
    const done = generate(next);
    pending.current = { byFile, done };

    return done;
  };

  const generate = async (next: DesignRecipe): Promise<Made | null> => {
    clearTable();
    const mine = ++token.current;
    setMaking(true);

    try {
      const study = { recipe: next, design: await engine.generate(next) };

      if (mine !== token.current) return null;
      setStudy(study);
      setExtra([]);
      setStoredRecipe(next);
      // "Change the study" must show this study, also when it came from a file.
      setInputs(rowsFromProblem(next.problem));
      setOutputs(next.outputs);
      setMethod(next.method);
      setStoredForm(mergeStoredForm(Object.fromEntries(Object.entries(next.config).map(([k, v]) => [k, String(v)]))));
      setKind("runs");

      return study;
    } catch (err) {
      if (mine === token.current) setError(message(err instanceof Error ? err : String(err)));

      return null;
    } finally {
      if (mine === token.current) setMaking(false);
    }
  };

  const formProblem = studyFormProblem(inputs, outputs);
  const sizeErrors = method ? designFormErrors(method, form, inputs.length) : {};

  const createDesign = () => {
    if (!method || formProblem || Object.keys(sizeErrors).length > 0) return;

    void make({
      method,
      config: designConfig(method, form, inputs.length),
      problem: {
        names: inputs.map((i) => i.name.trim()),
        marginals: inputs.flatMap((i) => {
          const { spec } = readRange(i);

          return spec ? [spec] : [];
        }),
      },
      outputs: outputs.map((o) => o.trim()),
    });
  };

  // --------------------------------------------------------------- the table

  const adopt = async (next: RawTable, byExample = false) => {
    const found = findRecipe(next);
    let current = latest.current;

    // A workbook made here says which study it belongs to. That beats the one on screen.
    if (found && JSON.stringify(found) !== JSON.stringify(current?.recipe)) {
      current = await make(found, true);

      if (!current) return;
    }

    const index = guessSheet(next);
    clearTable();
    setRaw(next);
    setSheetIndex(index);

    // A corrected copy of the same table keeps the choices made on it.
    if (!current && table && columnKey(interpretSheet(next.sheets[index])) === columnKey(table)) {
      setChosen(chosen);
      setRanges(ranges);
    }

    setFilledByExample(byExample);
    setKind(current ? "runs" : "data");
  };

  const load = async (name: string, read: () => Promise<RawTable>) => {
    // A study still being made for an earlier file must not land on top of this one.
    if (making && pending.current?.byFile) {
      token.current++;
      engine.cancel();
      setMaking(false);
    }

    const mine = ++opens.current;
    setOpening(name);
    setError(null);

    try {
      const next = await read();
      // The user asked for a study and then dropped its table: the study comes first.
      await pending.current?.done;

      if (mine === opens.current) await adopt(next);
    } catch (err) {
      if (mine !== opens.current) return;
      setOpening(null);
      setError(message(err instanceof Error ? err : String(err)));
    }
  };

  const open = async (file: File | undefined) => {
    if (file) await load(file.name, () => openFile(file));
  };

  const paste = (text: string) => void load("Pasted table", () => openText(text, "Pasted table"));

  // ---------------------------------------------------------------- running

  const matchReady =
    match !== null &&
    match.errors.length === 0 &&
    columnProblems.length === 0 &&
    (match.how !== "order" || orderAccepted) &&
    usableRuns.length > 0 &&
    (complete || leaveOut);

  const ready = design ? matchReady : data !== null && problem !== null;

  /** The numbers that go into a run: outputs, and inputs row by row. */
  const used = () => {
    if (design && sheet && table && match) {
      const D = design.nParams;
      // The whole design as it is: the worker then gets one copy of it, not two.
      const x = complete ? design.samples : new Float64Array(usableRuns.length * D);

      if (!complete) usableRuns.forEach((r, i) => x.set(design.samples.subarray(r * D, (r + 1) * D), i * D));

      return { columns: readRunOutputs(sheet, table, roles, match, usableRuns), x, rowCount: usableRuns.length, ids: usableRuns };
    }

    return { columns: data?.outputs ?? [], x: data?.x ?? new Float64Array(), rowCount: data?.rows.length ?? 0, ids: (data?.rows ?? []).map((r) => r + 1) };
  };

  const run = async () => {
    if (!ready || !problem || methods.length === 0 || orderError) return;
    drop();
    setConfirmed(true);
    const mine = token.current;
    const { columns, x, rowCount } = used();

    setProgress({ method: methods[0], step: 0, steps: methods.length, slice: 0, slices: columns.length });

    try {
      await engine.run(
        {
          problem,
          design: complete ? design : null,
          x,
          y: { columns, rowCount, label: raw?.source ?? "" },
          methods,
          order: parsedOrder.ok ? parsedOrder.value : 3,
        },
        (p) => {
          if (mine === token.current) setProgress(p);
        },
        (r) => {
          if (mine === token.current) setResults((list) => [...list, r]);
        },
      );
    } catch (err) {
      if (mine === token.current) setError(message(err instanceof Error ? err : String(err)));
    } finally {
      if (mine === token.current) setProgress(null);
    }
  };

  // -------------------------------------------------------------- downloads

  const guard = async (work: () => Promise<void> | void) => {
    try {
      await work();
    } catch (err) {
      setError(message(err instanceof Error ? err : String(err)));
    }
  };

  const source = `${raw?.source ?? ""}${raw && sheet && raw.sheets.length > 1 ? `, sheet ${sheet.name}` : ""}`;

  const leftOut = design
    ? (match?.missing ?? []).map((id) => `Run ${id} has no usable output.`)
    : rowProblems.flatMap((p) => p.problems);

  const rowsLeftOut = design ? (match?.missing.length ?? 0) : rowProblems.length;

  return {
    kind, error, setError,
    // start
    goTo: setKind,
    reset: () => {
      clearTable();
      setStudy(null);
      setKind(null);
    },
    savedRecipe,
    continueSaved: () => {
      if (savedRecipe) void make(savedRecipe);
    },
    open, opening, paste,
    openExampleTable: () => {
      setStudy(null);
      void adopt(readText(exampleTable(), "example-lab-export.csv"));
    },
    // table
    raw, sheet, sheetIndex, table, guesses, roles, columnProblems, unfilled, rowProblems, doubts, data, linked, outside, inputRanges, source,
    setSheet: (i: number) => {
      const keep = raw;
      clearTable();
      setRaw(keep);
      setSheetIndex(i);
    },
    setHeaderRow: (r: number | null) => {
      drop();
      setHeaderRowState(r);
      setChosen(EMPTY_ROLES);
      setRanges(new Map());
      setConfirmed(false);
      setLeaveOutState(false);
    },
    setDecimalMark: (m: DecimalMark) => {
      drop();
      setDecimalMarkState(m);
      setRanges(new Map());
      setConfirmed(false);
      setLeaveOutState(false);
    },
    setRole: (index: number, role: Role) => {
      drop();
      setChosen((m) => new Map(m).set(index, role));
      setConfirmed(false);
      setLeaveOutState(false);
    },
    setRange: (name: string, range: InputRange) => {
      drop();
      setRanges((m) => new Map(m).set(name, range));
      setConfirmed(false);
    },
    roundRanges: () => {
      drop();
      setRanges((m) => {
        const next = new Map(m);

        for (const r of inputRanges) {
          if (r.range.dist !== "uniform") continue;
          const wide = roundOutward(r.seen);
          next.set(r.name, { ...r.range, low: String(wide.low), high: String(wide.high) });
        }

        return next;
      });
      setConfirmed(false);
    },
    confirmed,
    leaveOut,
    setLeaveOut: (v: boolean) => {
      drop();
      setLeaveOutState(v);
    },
    orderAccepted,
    setOrderAccepted: (v: boolean) => {
      drop();
      setOrderAcceptedState(v);
    },
    // study form
    inputs, setInputs, outputs, setOutputs, method, setMethod, form,
    setForm: (patch: Partial<DesignForm>) => setStoredForm({ ...form, ...patch }),
    formProblem, sizeErrors, runsFor: (m: DesignMethod) => plannedRuns(m, form, inputs.length),
    createDesign, making, recipe, design, match, usableRuns, complete,
    editStudy: () => {
      clearTable();
      setStudy(null);
    },
    clearTable,
    loadExample: (id: string) => {
      const next = EXAMPLES.find((e) => e.id === id);

      if (!next) return;
      setInputs(next.inputs);
      setOutputs([next.output]);
    },
    /** The example whose model can fill in this design, or null. */
    example,
    fillExample: () => {
      if (design && example) void adopt(readText(filledRunTable(example, design), "example-runs.csv"), true);
    },
    /** Exact indices, only when the outputs came from the unchanged benchmark. */
    reference: filledByExample ? (example?.reference ?? null) : null,
    downloadRuns: (format: "xlsx" | "csv") =>
      void guard(async () => {
        if (!design || !recipe) return;

        if (format === "csv") downloadText("runs.csv", toCsv(runTable(design, recipe.outputs)), "text/csv");
        else downloadBlob("runs.xlsx", await toWorkbook(runWorkbook(design, recipe)));
      }),
    // analysis
    problem, methods, unavailable, designMethods, givenMethods,
    toggleMethod: (m: MethodKey) => {
      drop();
      const flip = (list: MethodKey[]) => (list.includes(m) ? list.filter((k) => k !== m) : [...list, m]);

      if (complete) setExtra(flip);
      else setPicked(flip);
    },
    order,
    setOrder: (v: string) => {
      drop();
      setOrder(v);
    },
    usesOrder, orderError, ready, run, progress, results, rowsLeftOut,
    rowsUsed: design ? usableRuns.length : (data?.rows.length ?? 0),
    cancel: () => {
      token.current++;
      engine.cancel();
      setProgress(null);
    },
    downloadResults: (format: "xlsx" | "csv") =>
      void guard(async () => {
        if (!problem || results.length === 0) return;

        if (format === "csv") {
          downloadText("results.csv", toCsv(resultsTable(results)), "text/csv");

          return;
        }

        const { columns, x, rowCount, ids } = used();
        const D = problem.names.length;

        const rows: OutCell[][] = [
          [design ? RUN_ID : "Row in your table", ...problem.names, ...columns.map((c) => yColumnLabel(c.output, c.time))],
          ...ids.map((id, i) => [id, ...x.subarray(i * D, (i + 1) * D), ...columns.map((c) => c.values[i])]),
        ];

        downloadBlob(
          "results.xlsx",
          await toWorkbook(resultsWorkbook(results, { source, problem, rowsUsed: rowCount, leftOut, version: __JAXGSA_VERSION__, data: rows })),
        );
      }),
  };
}

export type Study = ReturnType<typeof useStudy>;
