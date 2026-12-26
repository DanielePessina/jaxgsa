/**
 * The state of the studio. `View` holds what the user chose. Everything else
 * follows from it: the columns, the problems, the rows to use, the results.
 *
 * Two kinds of table share it: one that already holds inputs and outputs, and
 * a sampling design made here (`recipe`), empty or filled in.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { hashKey, useQuery } from "@tanstack/react-query";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { parseOrder, parseResamples } from "@/site/analysisGuards";
import { downloadBlob, downloadText } from "@/site/download";
import { yColumnLabel, type GeneratedDesign, type TimedResult } from "@/site/model";
import { blankRow, rowToSpec, type ProblemRow } from "@/site/problemRows";
import { load, save } from "@/site/session";
import type { RawSheet, RawTable } from "@/tables/cells";
import { resultsTable, resultsWorkbook, runTable, runWorkbook, toCsv, toWorkbook, type DesignRecipe, type OutCell } from "@/tables/exportTable";
import {
  findColumn, guessRoles, interpretSheet, matchName, roundOutward, RUN_ID,
  type DecimalMark, type Interpretation, type Role,
} from "@/tables/interpret";
import { openFile, openText } from "@/tables/openFile";
import { readText } from "@/tables/readText";
import {
  countOutside, findColumnProblems, findLinkedInputs, findMissingColumns, findRowProblems, findUsedColumnProblems, inputExtents, looksLikeDesignCsv, matchRuns, readData, readRunOutputs,
} from "@/tables/study";
import { ENGINES, type EngineKey } from "./engines";
import { EXAMPLES, exampleRecipe, exampleTable, filledDesign, findExample, type Example } from "./examples";
import { inputColour } from "./inputLook";
import { METHOD_FACTS } from "./methodFacts";
import { independentRuns, type Sample } from "./plan";
import { gridColumnKey, keepOrder, rankOrder, type RowOrder } from "./ranking";
import { sliceOf, useAnalyses, type Job } from "./useAnalyses";
import { createWorkerEngine } from "./workerEngine";

/** The distribution fields of a row, without its name. */
export type InputRange = Omit<ProblemRow, "name">;

interface View {
  /** Counts the opened tables, so results never move from one to the next. */
  opened: number;
  raw: RawTable | null;
  /** A design CSV without its study, noted but not blocking. */
  designCsv: boolean;
  /** The example whose table this is. The studio itself made that table. */
  example: Example | null;
  /** The model of the example fills the design as soon as it is there. */
  filling: boolean;
  recipe: DesignRecipe | null;
  sheet: number;
  headerRow: number | null | undefined;
  decimalMark: DecimalMark | undefined;
  /** What the user set. Anything else is a guess. */
  roles: ReadonlyMap<number, Role>;
  ranges: ReadonlyMap<string, InputRange>;
  /** What the user agreed to. A change to the data takes it back. */
  leaveOut: boolean;
  orderAccepted: boolean;
}

const FRESH = {
  headerRow: undefined, decimalMark: undefined, roles: new Map<number, Role>(), ranges: new Map<string, InputRange>(),
  leaveOut: false, orderAccepted: false, filling: false, designCsv: false,
} satisfies Partial<View>;

const BLANK: View = { ...FRESH, opened: 0, raw: null, example: null, recipe: null, sheet: 0 };

/** The visible sheet with the most rows is the likely one. */
function guessSheet(raw: RawTable): number {
  const size = raw.sheets.map((s) => (s.hidden ? 0 : interpretSheet(s).dataRows.length));

  return Math.max(0, size.indexOf(Math.max(...size)));
}

/** True when a table has a run_id column, or a column of the study. */
function belongsTo(table: Interpretation, { problem, outputs }: DesignRecipe): boolean {
  return table.columns.some((c) => matchName(c.name) === RUN_ID) || [...problem.names, ...outputs].some((n) => findColumn(table.columns, n));
}

const columnKey = (t: Interpretation) => JSON.stringify(t.columns.map((c) => [c.index, c.name]));

const open = (raw: RawTable, recipe: DesignRecipe | null, example: Example | null = null, designCsv = false): View => ({
  ...FRESH, opened: 1, raw, recipe, example, sheet: guessSheet(raw), designCsv,
});

/** Pick `ids` from row-major inputs and from every output. */
function pick(x: Float64Array, D: number, ids: number[]): Float64Array {
  const out = new Float64Array(ids.length * D);
  ids.forEach((r, i) => out.set(x.subarray(r * D, (r + 1) * D), i * D));

  return out;
}

export function useStudy(engine: EngineKey) {
  const [view, setView] = useState<View>(BLANK);

  const [order, setOrder] = useState(() => {
    const saved = load("order") ?? "";

    return parseOrder(saved).ok ? saved : "3";
  });

  /** The text of the setting, and the last number it held. The number stays while the text is wrong. */
  const [resamples, setResamples] = useState(() => {
    const saved = parseResamples(load("resamples") ?? "");
    const value = saved.ok ? saved.value : 1000;

    return { text: String(value), value };
  });

  const [shown, setShown] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [rowOrder, setRowOrder] = useState<RowOrder | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [opening, setOpening] = useState<{ name: string; pending: boolean; error: string | null }>({ name: "", pending: false, error: null });
  const openingId = useRef(0);
  const openingReader = useRef<AbortController | null>(null);
  const { raw, recipe } = view;
  const patch = (next: Partial<View>) => setView((v) => ({ ...v, ...next }));

  // ------------------------------------------------------- reading the table

  const sheet: RawSheet | null = raw?.sheets[view.sheet] ?? null;

  const table = useMemo(
    () => (sheet ? interpretSheet(sheet, { headerRow: view.headerRow, decimalMark: view.decimalMark }) : null),
    [sheet, view.headerRow, view.decimalMark],
  );

  const baseGuesses = useMemo(
    () => (sheet && table ? guessRoles(sheet, table, recipe ? { inputs: recipe.problem.names, outputs: recipe.outputs } : undefined) : null),
    [sheet, table, recipe],
  );

  const baseRoles = useMemo(
    () => new Map<number, Role>((table?.columns ?? []).map((c) => [c.index, view.roles.get(c.index) ?? baseGuesses?.get(c.index)?.role ?? "ignore"])),
    [table, view.roles, baseGuesses],
  );

  const guessedProblems = useMemo(
    () => (table ? findColumnProblems(table, baseRoles, recipe !== null, raw?.format === "text") : []),
    [table, baseRoles, recipe, raw],
  );

  const rowProblems = useMemo(
    () => (sheet && table && !recipe && guessedProblems.length === 0 && table.error === null ? findRowProblems(sheet, table, baseRoles) : []),
    [sheet, table, baseRoles, recipe, guessedProblems, table],
  );

  const usedRows = useMemo(() => {
    if (!table) return [];

    if (!view.leaveOut || rowProblems.length === 0) return table.dataRows;
    const skip = new Set(rowProblems.map((p) => p.row));

    return table.dataRows.filter((r) => !skip.has(r));
  }, [table, rowProblems, view.leaveOut]);

  const guesses = useMemo(
    () => (sheet && table && view.leaveOut && rowProblems.length > 0
      ? guessRoles(sheet, table, recipe ? { inputs: recipe.problem.names, outputs: recipe.outputs } : undefined, usedRows)
      : baseGuesses),
    [sheet, table, recipe, view.leaveOut, rowProblems.length, usedRows, baseGuesses],
  );

  const roles = useMemo(
    () => new Map<number, Role>((table?.columns ?? []).map((c) => [c.index, view.roles.get(c.index) ?? guesses?.get(c.index)?.role ?? "ignore"])),
    [table, view.roles, guesses],
  );

  const baseColumnProblems = useMemo(
    () => (table ? [...(table.error ? [table.error] : []), ...findColumnProblems(table, roles, recipe !== null, raw?.format === "text")] : []),
    [table, roles, recipe, raw],
  );

  // --------------------------------------------------------------- the study

  const making = useQuery({
    queryKey: ["design", recipe],
    enabled: recipe !== null,
    queryFn: async ({ signal }) => {
      if (!recipe) throw new Error("There is no study to make.");
      const worker = createWorkerEngine(engine);
      signal.addEventListener("abort", worker.cancel);

      return worker.generate(recipe);
    },
  });

  const design: GeneratedDesign | null = (recipe && making.data) ?? null;

  const match = useMemo(() => (sheet && table && design ? matchRuns(sheet, table, roles, design) : null), [sheet, table, roles, design]);

  const complete = design !== null && match !== null && match.missing.length === 0;

  // ---------------------------------------------------------- rows and ranges

  /** Rows of an ordinary table that can be used. */
  const data = useMemo(() => {
    if (!sheet || !table || recipe || baseColumnProblems.length > 0 || (rowProblems.length > 0 && !view.leaveOut)) return null;
    const d = readData(sheet, table, roles, new Set(rowProblems.map((p) => p.row)));

    return d.rows.length > 0 ? d : null;
  }, [sheet, table, roles, recipe, baseColumnProblems, rowProblems, view.leaveOut]);

  const columnProblems = useMemo(
    () => [...baseColumnProblems, ...(table && data ? findUsedColumnProblems(table, roles, data) : [])],
    [baseColumnProblems, table, roles, data],
  );

  /** Every input column with its range: the user's, or the lowest and highest value seen in the rows in use. */
  const inputRanges = useMemo(() => {
    const extents = data ? new Map(inputExtents(data).map((extent, j) => [data.inputNames[j], extent])) : null;

    return (table?.columns ?? []).flatMap((c) => {
      if (recipe || roles.get(c.index) !== "input" || c.kind !== "number") return [];
      const seen = extents?.get(c.name) ?? { low: c.min, high: c.max };
      const own = view.ranges.get(c.name);
      const range = own ?? { ...blankRow(), low: String(seen.low), high: String(seen.high) };

      return [{ name: c.name, index: c.index, seen, range, guessed: own === undefined, ...rowToSpec(range) }];
    });
  }, [table, roles, view.ranges, recipe, data]);

  const badRange = inputRanges.find((r) => r.error) ?? null;

  const problem = useMemo((): ProblemSpec | null => {
    if (recipe) return recipe.problem;

    if (columnProblems.length > 0) return null;
    const marginals = inputRanges.flatMap((r) => (r.spec ? [r.spec] : []));

    return data && marginals.length === data.inputNames.length ? { names: data.inputNames, marginals } : null;
  }, [recipe, columnProblems, data, inputRanges]);

  const linked = useMemo(() => (data ? findLinkedInputs(data) : []), [data]);

  /** Everything worth knowing that stops nothing. */
  const notes = useMemo(() => {
    const count = (rows: number) => `${rows.toLocaleString("en")} row${rows === 1 ? " has" : "s have"}`;

    return [
      ...(table?.columns ?? []).flatMap((c) => (view.roles.has(c.index) ? [] : (guesses?.get(c.index)?.doubt ?? []))),
      ...(table && recipe && match ? findMissingColumns(table, recipe.problem.names, recipe.outputs, match.how) : []),
      ...(data && problem ? problem.marginals : []).flatMap((m, j) => {
        const rows = data && m.kind !== "categorical" ? countOutside(data, j, m.low ?? -Infinity, m.high ?? Infinity) : 0;

        return rows > 0 ? [`${count(rows)} a value of ${problem?.names[j]} outside the range you gave.`] : [];
      }),
      ...linked.map((l) => `${l.a} and ${l.b} move together in your table (correlation ${l.correlation.toFixed(2)}). PCE and Shapley assume independent inputs.`),
      ...(table?.decimalUnclear ? ["Some numbers can be read with either decimal mark. Check the decimals under Reading options."] : []),
      ...(view.designCsv && !view.recipe
        ? ["This file has a run_id column, so it may come from a sampling design. The rows are not a random sample, so the results of the general methods can be wrong. Opening runs.xlsx restores the study."]
        : []),
      ...(match?.notes ?? []),
    ];
  }, [table, guesses, view.roles, recipe, match, data, problem, linked, view.designCsv, view.recipe]);

  // ------------------------------------------------------------- calculation

  const samples = useMemo((): { all: Sample | null; random: Sample } | null => {
    if (data) return { all: null, random: { x: data.x, columns: data.outputs, ids: data.rows.map((r) => r + 1) } };

    const trusted =
      match !== null && match.errors.length === 0 && columnProblems.length === 0 &&
      (match.how !== "order" || view.orderAccepted) && (match.missing.length === 0 || view.leaveOut);

    if (!sheet || !table || !design || !match || !trusted) return null;
    const gone = new Set(match.missing);

    const sample = (ids: number[]): Sample => ({
      ids,
      x: ids.length === design.nRuns ? design.samples : pick(design.samples, design.nParams, ids),
      columns: readRunOutputs(sheet, table, roles, match, ids),
    });

    return {
      all: gone.size === 0 ? sample(Array.from({ length: design.nRuns }, (_, i) => i)) : null,
      random: sample(independentRuns(design).filter((i) => !gone.has(i))),
    };
  }, [data, match, columnProblems, view.orderAccepted, view.leaveOut, sheet, table, design, roles]);

  const parsedOrder = parseOrder(order);
  const usedOrder = parsedOrder.ok ? parsedOrder.value : null;
  const changes = [view.opened, view.sheet, view.headerRow, view.decimalMark, [...roles], view.leaveOut, usedOrder, problem];
  const jobKey = hashKey([engine, ...changes]);
  const parsedResamples = parseResamples(resamples.text);

  const job = useMemo((): Job | null => {
    if (!samples || !problem || usedOrder === null) return null;

    return { key: jobKey, problem, design, all: samples.all, sample: samples.random, complete, linked, order: usedOrder, resamples: resamples.value };
  }, [samples, problem, usedOrder, jobKey, design, complete, linked, resamples.value]);

  const outputs = (samples?.random.columns ?? []).map((c) => ({ ...c, label: yColumnLabel(c.output, c.time) }));
  const output = outputs.find((o) => o.label === shown) ?? outputs[0] ?? null;
  const { methods, left, startError, retryStart } = useAnalyses(engine, job, output?.label ?? null);
  const inputs = problem?.names ?? [];
  // The first method with a result sorts the rows. One that still runs is waited for, unless it is late.
  const lead = methods.find((m) => (m.status === "computing" && !m.late) || sliceOf(m, output?.label));
  const leader = lead && sliceOf(lead, output?.label)?.columns.find((c) => c.key === METHOD_FACTS[lead.method].main);
  const inputsKey = hashKey([view.opened, view.sheet, inputs]);
  const kept = keepOrder(rowOrder, inputsKey, hashKey([changes, output?.label]), lead && leader ? { by: gridColumnKey(lead.method, leader.key), values: leader.values } : null);

  // The order of the last render decides about this one, so it is state that follows the results.
  if (kept !== rowOrder) setRowOrder(kept);

  const sortBy = (by: string, values: ArrayLike<number>) =>
    setRowOrder({ inputs: inputsKey, from: "", by, rows: rankOrder(values), first: kept?.first ?? 0, chosen: true });

  const input = picked !== null && inputs.includes(picked) ? picked : (inputs[kept?.first ?? 0] ?? null);

  /** The rows behind the plot: the independent runs of a design, or all of them when there are none. */
  const plotted = samples ? (samples.random.ids.length > 0 ? samples.random : samples.all) : null;

  const points = useMemo(() => {
    const at = input === null || !problem ? -1 : problem.names.indexOf(input);
    const y = plotted?.columns.find((c) => yColumnLabel(c.output, c.time) === output?.label)?.values;

    return plotted && problem && y && at >= 0 ? { x: Float64Array.from(y, (_, i) => plotted.x[i * problem.names.length + at]), y } : null;
  }, [plotted, problem, input, output?.label]);

  // ------------------------------------------------------------------ opening

  const startOpening = (name: string, read: (signal: AbortSignal) => Promise<RawTable>) => {
    // Only the last call gets its answer back, so an older file never lands on top of a newer one.
    openingReader.current?.abort();
    const controller = new AbortController();
    openingReader.current = controller;
    const id = ++openingId.current;
    const current = () => openingId.current === id;
    setOpening({ name, pending: true, error: null });

    void (async () => {
      try {
        const [next, { findRecipe, loadRecipe }] = await Promise.all([read(controller.signal), import("./recipe")]);

        if (!current()) return;
        openingReader.current = null;
        setOpening({ name: "", pending: false, error: null });
        const found = findRecipe(next);
        const remembered = loadRecipe();
        const seenSheet = next.sheets[guessSheet(next)];
        const seen = interpretSheet(seenSheet);
        const hasIds = seen.columns.some((c) => matchName(c.name) === RUN_ID);

        setView((v) => {
          // A workbook made here names its study. A table with run numbers belongs to the last one.
          const study =
            found ??
            (v.recipe && belongsTo(seen, v.recipe) ? v.recipe : null) ??
            (remembered && hasIds && remembered.outputs.some((n) => findColumn(seen.columns, n)) ? remembered : null);

          const promptDesign = study === null && looksLikeDesignCsv(seenSheet, seen);

          const same = !study && !v.recipe && table && columnKey(seen) === columnKey(table);

          return {
            ...open(next, study, null, promptDesign),
            opened: v.opened + 1,
            // A corrected copy of the same table keeps the choices made on it.
            roles: same ? v.roles : FRESH.roles,
            ranges: same ? v.ranges : FRESH.ranges,
          };
        });
      } catch (err) {
        if (!current() || controller.signal.aborted) return;
        openingReader.current = null;
        setOpening({ name: "", pending: false, error: err instanceof Error ? err.message : String(err) });
      }
    })();
  };

  const cancelOpening = () => {
    openingId.current += 1;
    openingReader.current?.abort();
    openingReader.current = null;
    setOpening((old) => (old.pending || old.error !== null ? { name: "", pending: false, error: null } : old));
  };

  /** Put something else on the page. A file that is still opening no longer counts. */
  const show = (next: View) => {
    cancelOpening();
    setSaveError(null);
    setView((v) => ({ ...next, opened: v.opened + 1 }));
  };

  useEffect(() => save("order", order), [order]);
  useEffect(() => save("resamples", String(resamples.value)), [resamples.value]);

  // -------------------------------------------------------------- downloads

  const example = useMemo(() => (recipe ? findExample(recipe) : null), [recipe]);

  // The design of an example is there: fill it in, as the button of that name does.
  useEffect(() => {
    if (!view.filling || !design || !recipe || !example) return;
    const filled = open(readText(filledDesign(example, design), example.label), recipe, example);
    setView((v) => ({ ...filled, opened: v.opened + 1 }));
  }, [view.filling, design, recipe, example]);

  const results: TimedResult[] = methods.flatMap((m) => m.result ?? []);

  const download = async (work: () => Promise<void> | void) => {
    setSaveError(null);

    try {
      await work();
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    }
  };

  const used = samples?.all ?? samples?.random ?? null;
  const missing = match?.missing ?? [];

  return {
    engine: ENGINES[engine].title,
    view, raw, recipe, design, sheet, table, roles, guesses, match, complete,
    making: recipe !== null && (making.isPending || (view.filling && !making.isError)),
    error: saveError ?? opening.error ?? making.error?.message ?? table?.error ?? null,
    opening: opening.pending ? opening.name : null,
    columnProblems, rowProblems, notes, inputRanges, badRange, problem, orderError: parsedOrder.ok ? null : parsedOrder.message,

    openFile: (file: File) => startOpening(file.name, (signal) => openFile(file, signal)),
    openText: (text: string) => startOpening("Pasted table", (signal) => openText(text, "Pasted table", signal)),
    /** An example with its outputs. The reactor is an ordinary table. The others fill a Sobol design. */
    loadExample: (id: string) => {
      const found = EXAMPLES.find((e) => e.id === id);

      if (!found) return;

      if (found.opensAt) setShown(found.opensAt);

      if (found.id === "reactor") show(open(readText(exampleTable(), found.label), null, found));
      else show({ ...BLANK, example: found, filling: true, recipe: exampleRecipe(found) });
    },
    startStudy: (next: DesignRecipe) => show({ ...BLANK, recipe: next }),
    /** Read a returned table without its study. */
    leaveStudy: () => raw && show(open(raw, null)),
    /** Back to the empty design. */
    emptyRuns: () => recipe && show({ ...BLANK, recipe }),
    fillExample: () => {
      if (design && example) show(open(readText(filledDesign(example, design), example.label), recipe, example));

      if (example?.opensAt) setShown(example.opensAt);
    },
    fillableBy: example,
    /** Exact indices, only when the outputs came from the unchanged benchmark. */
    reference: view.example?.reference ? view.example : null,

    setSheet: (index: number) => patch({ ...FRESH, sheet: index }),
    setHeaderRow: (row: number | null) => patch({ ...FRESH, decimalMark: view.decimalMark, headerRow: row }),
    setDecimalMark: (mark: DecimalMark) => patch({ decimalMark: mark, ranges: FRESH.ranges, leaveOut: false }),
    setRole: (index: number, role: Role) => patch({ roles: new Map(view.roles).set(index, role), leaveOut: false }),
    setRange: (name: string, range: InputRange) => patch({ ranges: new Map(view.ranges).set(name, range) }),
    roundRanges: () =>
      patch({
        ranges: new Map([
          ...view.ranges,
          ...inputRanges.flatMap((r): [string, InputRange][] => {
            if (!r.guessed) return [];
            const wide = roundOutward(r.seen);

            return r.range.dist === "uniform" ? [[r.name, { ...r.range, low: String(wide.low), high: String(wide.high) }]] : [];
          }),
        ]),
      }),
    setLeaveOut: (leaveOut: boolean) => patch({ leaveOut }),
    setOrderAccepted: (orderAccepted: boolean) => patch({ orderAccepted }),
    order, setOrder,
    resamples: resamples.text,
    setResamples: (text: string) => {
      const next = parseResamples(text);
      setResamples((old) => ({ text, value: next.ok ? next.value : old.value }));
    },
    resamplesError: parsedResamples.ok ? null : parsedResamples.message,

    /** Null while something stands between the table and a result. */
    ready: job !== null,
    outputs, output, showOutput: setShown, methods, left, startError, retryStart,
    /** The input that the table, the grid and the plot mark. */
    input, pickInput: setPicked, points, rowOrder: kept, sortBy,
    colourOf: (name: string) => inputColour(engine, inputs.length, inputs.indexOf(name), name === input),
    rowsUsed: used?.ids.length ?? 0,
    /** Rows that the methods for any table use. */
    independentRows: samples?.random.ids.length ?? 0,
    rowsLeftOut: recipe ? missing.length : rowProblems.length,

    downloadRuns: (format: "xlsx" | "csv") =>
      void download(async () => {
        if (!design || !recipe) return;

        if (format === "csv") downloadText("runs.csv", toCsv(runTable(design, recipe.outputs)), "text/csv");
        else downloadBlob("runs.xlsx", await toWorkbook(runWorkbook(design, recipe)));
      }),
    downloadResults: (format: "xlsx" | "csv") =>
      void download(async () => {
        if (!problem || !used || results.length === 0) return;

        if (format === "csv") {
          downloadText("results.csv", toCsv(resultsTable(results)), "text/csv");

          return;
        }

        const D = problem.names.length;

        const rows: OutCell[][] = [
          [recipe ? RUN_ID : "Row in your table", ...problem.names, ...used.columns.map((c) => yColumnLabel(c.output, c.time))],
          ...used.ids.map((id, i) => [id, ...used.x.subarray(i * D, (i + 1) * D), ...used.columns.map((c) => c.values[i])]),
        ];

        const source = `${raw?.source ?? ""}${raw && sheet && raw.sheets.length > 1 ? `, sheet ${sheet.name}` : ""}`;
        const leftOut = recipe ? missing.map((id) => `Run ${id} has no usable output.`) : rowProblems.flatMap((p) => p.problems);

        downloadBlob(
          "results.xlsx",
          await toWorkbook(resultsWorkbook(results, { source, problem, rowsUsed: used.ids.length, leftOut, version: __JAXGSA_VERSION__, data: rows })),
        );
      }),
  };
}

export type Study = ReturnType<typeof useStudy>;
