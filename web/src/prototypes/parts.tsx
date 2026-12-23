/** Pieces that all three directions share. */

import { useEffect, useMemo, useRef, useState } from "react";
import { Download, FileSpreadsheet, UploadCloud } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { AnalysisResult, DesignMethod } from "@/site/engine";
import { yColumnLabel } from "@/site/engine";
import { efastDefaultPoints } from "@/site/designForm";
import type { MethodKey } from "@/site/methods";
import type { Interpretation, Role, TableColumn } from "@/tables/interpret";
import { readNumber } from "@/tables/interpret";
import type { RawSheet } from "@/tables/cells";
import { isNumber } from "@/tables/cells";
import type { Study } from "./useStudy";

/** What each method measures and needs. Facts only, no advice. */
export const FACTS = {
  sobol: { title: "Sobol", main: "ST", measures: "Share of output variation from each input, alone (S1) and with its interactions (ST)." },
  morris: { title: "Morris", main: "mu_star", measures: "Average size of the output change when one input moves (mu*), and how uneven that change is (sigma)." },
  kucherenko: { title: "Kucherenko", main: "ST", measures: "Shares of output variation (S1, ST) from a conditional design." },
  efast: { title: "eFAST", main: "ST", measures: "Shares of output variation (S1, ST) read from sine-wave sweeps of each input." },
  pce: { title: "PCE", main: "ST", measures: "Shares of output variation (S1, ST) from a polynomial fitted to your rows. Uses your ranges." },
  shapley: { title: "Shapley", main: "Sh", measures: "Output variation split between inputs so that the shares add up to 1. Uses the same fit as PCE and your ranges." },
  borgonovo: { title: "Borgonovo", main: "delta", measures: "How much the whole output distribution moves when an input is fixed (delta). Does not use your ranges." },
  pawn: { title: "PAWN", main: "pawn", measures: "Largest gap between output distributions with an input fixed and not fixed. Uses your ranges." },
} satisfies Record<MethodKey, { title: string; main: string; measures: string }>;

function factsFor(method: string) {
  return Object.entries(FACTS).find(([k]) => k === method)?.[1] ?? { title: method, main: "", measures: "" };
}

export const ROLE_STYLE = {
  input: "border-primary/50 bg-primary/10 text-primary",
  output: "border-amber-600/50 bg-amber-500/15 text-amber-800 dark:text-amber-300",
  ignore: "border-border bg-muted text-muted-foreground",
} satisfies Record<Role, string>;

export const ROLE_LABEL = { input: "Input", output: "Output", ignore: "Ignored" } satisfies Record<Role, string>;

export const plural = (n: number, word: string) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

/** Three to four significant digits, for reading rather than for copying. */
export const short = (v: number): string => (Number.isFinite(v) ? String(Number(v.toPrecision(4))) : "–");

export function RoleSelect({ column, role, onChange }: { column: TableColumn; role: Role; onChange: (r: Role) => void }) {
  return (
    <select
      aria-label={`Use of column ${column.name}`}
      value={role}
      onChange={(e) => {
        // SAFETY: the options below are the three roles.
        onChange(e.target.value as Role);
      }}
      className={`h-8 cursor-pointer rounded-full border px-2.5 text-xs font-medium ${ROLE_STYLE[role]}`}
    >
      <option value="input">Input</option>
      <option value="output">Output</option>
      <option value="ignore">Ignored</option>
    </select>
  );
}

/** Drop, pick or paste a table. */
export function DropZone({ study, title, big = false }: { study: Study; title: string; big?: boolean }) {
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        void study.open(e.dataTransfer.files[0]);
      }}
      className={`rounded-xl border-2 border-dashed text-center transition-colors ${big ? "px-6 py-12" : "px-4 py-6"} ${
        over ? "border-primary bg-primary/10" : "border-primary/35 bg-card"
      }`}
    >
      <UploadCloud className="mx-auto size-8 text-primary" aria-hidden />
      <p className={`mt-3 font-medium ${big ? "text-xl" : "text-base"}`}>{title}</p>
      <p className="mt-1 text-sm text-muted-foreground">Excel, CSV, TSV or Parquet. You can also copy cells and press Ctrl+V or ⌘V.</p>
      <div className="mt-4 flex flex-wrap justify-center gap-2">
        <Button type="button" size="lg" disabled={study.opening !== null} onClick={() => input.current?.click()}>
          <FileSpreadsheet aria-hidden /> {study.opening ? `Opening ${study.opening}…` : "Choose a file"}
        </Button>
      </div>
      <input
        ref={input}
        type="file"
        aria-label={title}
        accept=".xlsx,.xlsm,.csv,.tsv,.txt,.parquet,.pq"
        className="sr-only"
        onChange={(e) => {
          void study.open(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
    </div>
  );
}

/** Take a pasted table anywhere on the page, except inside a text field. */
export function usePasteTable(study: Study) {
  const paste = useRef(study.paste);
  paste.current = study.paste;

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.closest("input, textarea, select")) return;
      const text = e.clipboardData?.getData("text/plain") ?? "";

      if (!/[\t\n;,]/.test(text)) return;
      e.preventDefault();
      paste.current(text);
    };

    document.addEventListener("paste", onPaste);

    return () => document.removeEventListener("paste", onPaste);
  }, []);
}

/** How the file was read: sheet, header row, decimal mark. */
export function ReadingOptions({ study }: { study: Study }) {
  const { raw, table, sheet } = study;

  if (!raw || !table || !sheet) return null;
  const field = "h-8 rounded-md border border-input bg-background px-2 text-sm";

  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
      {raw.sheets.length > 1 && (
        <label className="flex items-center gap-2">
          Sheet
          <select className={field} value={study.sheetIndex} onChange={(e) => study.setSheet(Number(e.target.value))}>
            {raw.sheets.map((s, i) => (
              <option key={s.name} value={i}>
                {s.name}
                {s.hidden ? " (hidden)" : ""}
              </option>
            ))}
          </select>
        </label>
      )}
      <label className="flex items-center gap-2">
        Column names are in row
        <select
          className={field}
          value={table.headerRow ?? -1}
          onChange={(e) => study.setHeaderRow(Number(e.target.value) < 0 ? null : Number(e.target.value))}
        >
          <option value={-1}>none</option>
          {sheet.rows.slice(0, 30).map((_, i) => (
            <option key={i} value={i}>
              {i + 1}
            </option>
          ))}
        </select>
      </label>
      {raw.format === "text" && (
        <label className="flex items-center gap-2">
          Decimals
          <select
            className={field}
            value={table.decimalMark}
            onChange={(e) => study.setDecimalMark(e.target.value === "comma" ? "comma" : "point")}
          >
            <option value="point">1.5</option>
            <option value="comma">1,5</option>
          </select>
        </label>
      )}
    </div>
  );
}

export function Notes({ study }: { study: Study }) {
  const notes = [
    ...(study.raw?.notes ?? []),
    ...(study.table?.notes ?? []),
    ...(study.table?.decimalUnclear ? ["Some numbers can be read with either decimal mark. Check the setting."] : []),
    ...(study.match?.notes ?? []),
  ];

  return notes.length === 0 ? null : <p className="text-sm text-muted-foreground">{notes.join(" ")}</p>;
}

export function ErrorNote({ study }: { study: Study }) {
  return study.error ? (
    <p role="alert" className="rounded-lg border border-destructive/50 bg-destructive/5 px-4 py-3 text-sm">
      {study.error}
    </p>
  ) : null;
}

/** Every problem that needs a decision, with the choice next to it. */
export function Problems({ study, onShowRow }: { study: Study; onShowRow?: (row: number) => void }) {
  const { columnProblems, rowProblems, match, design, table } = study;
  const [all, setAll] = useState(false);
  const box = `space-y-2 rounded-lg border p-4 text-sm ${study.leaveOut || study.orderAccepted ? "border-border bg-card" : "border-destructive/40 bg-destructive/5"}`;
  const lines = design ? (match?.errors ?? []) : columnProblems;

  if (design && ![...study.roles.values()].includes("output")) {
    return (
      <div className="space-y-4">
        <p className={box}>This run table has no results yet. Run your model once per row, write each result in the last column, and add the table again.</p>
        <DropZone study={study} title="Drop the filled-in table" />
      </div>
    );
  }

  if (lines.length > 0 || (design && columnProblems.length > 0)) {
    const list = design ? [...lines, ...columnProblems.filter((p) => p.includes("output"))] : lines;

    if (list.length > 0) {
      return (
        <div role="alert" className={box}>
          {list.slice(0, 6).map((t) => (
            <p key={t}>{t}</p>
          ))}
          {list.length > 6 && <p>And {list.length - 6} more.</p>}
        </div>
      );
    }
  }

  if (match?.how === "order") {
    return (
      <label className={`${box} flex items-start gap-2`}>
        <input type="checkbox" className="mt-1 size-4 accent-primary" checked={study.orderAccepted} onChange={(e) => study.setOrderAccepted(e.target.checked)} />
        <span>This table has no run_id and no inputs. The rows are in the same order as the run table I downloaded.</span>
      </label>
    );
  }

  if (design && match && match.missing.length > 0) {
    return (
      <div className={box}>
        <p>
          {plural(match.missing.length, "run")} of {design.nRuns} {match.missing.length === 1 ? "has" : "have"} no usable output:{" "}
          {match.missing.slice(0, 12).join(", ")}
          {match.missing.length > 12 ? "…" : ""}. {FACTS[design.method].title} needs every run.
        </p>
        <label className="flex items-start gap-2">
          <input type="checkbox" className="mt-1 size-4 accent-primary" checked={study.leaveOut} onChange={(e) => study.setLeaveOut(e.target.checked)} />
          <span>Leave these runs out and use the methods that accept any set of rows: PCE, Shapley, Borgonovo, PAWN.</span>
        </label>
      </div>
    );
  }

  if (!design && rowProblems.length > 0) {
    const shown = all ? rowProblems : rowProblems.slice(0, 5);

    return (
      <div className={box}>
        <p className="font-medium">
          {plural(rowProblems.length, "row")} of {table?.dataRows.length} cannot be used as they are.
        </p>
        <ul className="space-y-1">
          {shown.map((p) => (
            <li key={p.row}>
              {onShowRow ? (
                <button type="button" className="cursor-pointer text-left underline-offset-2 hover:underline" onClick={() => onShowRow(p.row)}>
                  {p.problems.join(" ")}
                </button>
              ) : (
                p.problems.join(" ")
              )}
            </li>
          ))}
        </ul>
        {rowProblems.length > 5 && (
          <button type="button" className="cursor-pointer underline" onClick={() => setAll(!all)}>
            {all ? "Show fewer" : `Show all ${rowProblems.length}`}
          </button>
        )}
        <label className="flex items-start gap-2 pt-1">
          <input type="checkbox" className="mt-1 size-4 accent-primary" checked={study.leaveOut} onChange={(e) => study.setLeaveOut(e.target.checked)} />
          <span>Leave {rowProblems.length === 1 ? "this row" : `these ${rowProblems.length} rows`} out. Or correct the file and add it again.</span>
        </label>
      </div>
    );
  }

  return null;
}

/** Facts that change how the numbers read. */
export function Cautions({ study }: { study: Study }) {
  const lines = [
    ...study.outside.map((o) => `${plural(o.n, "row")} ${o.n === 1 ? "has" : "have"} ${o.name} outside the range you gave.`),
    ...study.linked
      .slice(0, 3)
      .map((l) => `${l.a} and ${l.b} move together in your table (correlation ${l.correlation.toFixed(2)}). PCE and Shapley here assume that inputs are independent.`),
  ];

  return lines.length === 0 ? null : (
    <div className="space-y-1 rounded-lg border border-amber-600/40 bg-amber-500/10 p-4 text-sm">
      {lines.map((l) => (
        <p key={l}>{l}</p>
      ))}
    </div>
  );
}

export function RangeFields({ study, name }: { study: Study; name: string }) {
  const r = study.rangeOf(name);
  const bad = study.rangeProblem(name);
  const cls = "h-8 w-full min-w-0 rounded-md border border-input bg-background px-2 text-sm tabular-nums aria-invalid:border-destructive";

  return (
    <span className="flex items-center gap-1.5">
      <input inputMode="decimal" aria-label={`Lowest ${name}`} aria-invalid={bad !== null} className={cls} value={r.low} onChange={(e) => study.setRange(name, { ...r, low: e.target.value })} />
      <span className="text-xs text-muted-foreground">to</span>
      <input inputMode="decimal" aria-label={`Highest ${name}`} aria-invalid={bad !== null} className={cls} value={r.high} onChange={(e) => study.setRange(name, { ...r, high: e.target.value })} />
    </span>
  );
}

/** Ranked bars for one method and output, with a method and output switch. */
export function Results({ study, compact = false }: { study: Study; compact?: boolean }) {
  const { results, running } = study;
  const [method, setMethod] = useState("");
  const [slice, setSlice] = useState(0);
  const result = results.find((r) => r.method === method) ?? results[0];

  if (!result) {
    return <p role="status" className="text-sm text-muted-foreground">{running ? "Computing…" : "Results show up here."}</p>;
  }

  const s = result.slices[Math.min(slice, result.slices.length - 1)];
  const facts = factsFor(result.method);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-lg font-medium">
          What moves{" "}
          {result.slices.length > 1 ? (
            <select aria-label="Output" className="rounded-md border border-input bg-background px-2 py-0.5 text-base" value={slice} onChange={(e) => setSlice(Number(e.target.value))}>
              {result.slices.map((x, i) => (
                <option key={i} value={i}>{yColumnLabel(x.output, x.time)}</option>
              ))}
            </select>
          ) : (
            yColumnLabel(s.output, s.time)
          )}
        </h3>
      </div>
      {results.length > 1 && (
        <div role="group" aria-label="Method" className="flex flex-wrap gap-1">
          {results.map((r) => (
            <button key={r.method} type="button" aria-pressed={r === result} onClick={() => setMethod(r.method)} className={`cursor-pointer rounded-full border px-3 py-1 text-sm ${r === result ? "border-primary bg-primary text-primary-foreground" : "border-border hover:bg-muted"}`}>
              {factsFor(r.method).title}
            </button>
          ))}
        </div>
      )}
      <Bars result={result} main={facts.main} slice={Math.min(slice, result.slices.length - 1)} compact={compact} />
      <p className="text-sm text-muted-foreground">{facts.measures}</p>
      {s.fit && <p className="text-sm text-muted-foreground">The fitted polynomial explains {(Math.floor(1000 * s.fit.explainedVariance) / 10).toFixed(1)}% of the variation in this output.</p>}
      {(result.warnings ?? []).map((w) => (
        <p key={w} role="alert" className="rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-sm">{w}</p>
      ))}
      <div className="flex flex-wrap gap-2">
        <Button type="button" onClick={() => void study.downloadResults("xlsx")}><Download aria-hidden /> Results (.xlsx)</Button>
        <Button type="button" variant="outline" onClick={() => void study.downloadResults("csv")}><Download aria-hidden /> Results (.csv)</Button>
      </div>
      {study.leftOut.length > 0 && <p className="text-sm text-muted-foreground">{plural(study.leftOut.length, "row")} left out. The Excel file lists them.</p>}
    </div>
  );
}

function Bars({ result, main, slice, compact }: { result: AnalysisResult; main: string; slice: number; compact: boolean }) {
  const s = result.slices[slice];
  const lead = s.columns.find((c) => c.key === main) ?? s.columns[0];
  const others = s.columns.filter((c) => c !== lead);
  const order = result.parameters.map((_, i) => i).sort((a, b) => lead.values[b] - lead.values[a]);
  const top = Math.max(...lead.values, 1e-12);

  return (
    <table className="w-full border-separate border-spacing-y-1.5 text-sm">
      <thead>
        <tr className="text-xs text-muted-foreground">
          <th className="text-left font-normal">Input</th>
          <th className="w-1/2 text-left font-normal">{lead.label}</th>
          <th className="text-right font-normal"><span className="sr-only">{lead.label} value</span></th>
          {!compact && others.map((c) => <th key={c.key} className="pl-3 text-right font-normal">{c.label}</th>)}
        </tr>
      </thead>
      <tbody>
        {order.map((i) => (
          <tr key={result.parameters[i]}>
            <th scope="row" className="max-w-40 truncate pr-3 text-left font-medium" title={result.parameters[i]}>{result.parameters[i]}</th>
            <td>
              <span className="block h-5 rounded-r-sm bg-[var(--chart-bar-1)]" style={{ width: `${Math.max(0, (100 * lead.values[i]) / top)}%`, minWidth: 2 }} />
            </td>
            <td className="pl-2 text-right tabular-nums">{lead.values[i].toFixed(3)}</td>
            {!compact && others.map((c) => <td key={c.key} className="pl-3 text-right tabular-nums text-muted-foreground">{c.values[i].toFixed(3)}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Small histogram of a number column. */
export function Spark({ sheet, table, column, className }: { sheet: RawSheet; table: Interpretation; column: TableColumn; className?: string }) {
  const bins = useMemo(() => {
    const out = Array.from({ length: 14 }, () => 0);

    if (!(column.max > column.min)) return out;

    for (const r of table.dataRows) {
      const v = readNumber(sheet.rows[r][column.index], table.decimalMark);

      if (isNumber(v)) out[Math.min(13, Math.floor((14 * (v - column.min)) / (column.max - column.min)))]++;
    }

    return out;
  }, [sheet, table, column]);

  const top = Math.max(...bins, 1);

  return (
    <svg viewBox="0 0 70 18" preserveAspectRatio="none" aria-hidden className={`h-5 w-full ${className ?? "text-primary/60"}`}>
      {bins.map((n, i) => (
        <rect key={i} x={i * 5} width={4} y={18 - (17 * n) / top} height={(17 * n) / top} fill="currentColor" />
      ))}
    </svg>
  );
}

const DESIGNS: DesignMethod[] = ["sobol", "morris", "kucherenko", "efast"];

/** Study form: inputs with ranges, and the output name. */
export function InputsForm({ study }: { study: Study }) {
  const cls = "h-9 w-full min-w-0 rounded-md border border-input bg-background px-2 text-sm";
  const { inputs, setInputs } = study;
  const set = (i: number, patch: Partial<(typeof inputs)[number]>) => setInputs(inputs.map((r, k) => (k === i ? { ...r, ...patch } : r)));

  return (
    <div className="space-y-2">
      <div className="grid grid-cols-[1fr_5rem_5rem_2rem] gap-2 text-xs text-muted-foreground">
        <span>Input</span><span>Lowest</span><span>Highest</span><span />
      </div>
      {inputs.map((r, i) => (
        <div key={i} className="grid grid-cols-[1fr_5rem_5rem_2rem] gap-2">
          <input aria-label={`Name of input ${i + 1}`} className={cls} value={r.name} placeholder="Temperature (°C)" onChange={(e) => set(i, { name: e.target.value })} />
          <input aria-label={`Lowest value of input ${i + 1}`} inputMode="decimal" className={cls} value={r.low} onChange={(e) => set(i, { low: e.target.value })} />
          <input aria-label={`Highest value of input ${i + 1}`} inputMode="decimal" className={cls} value={r.high} onChange={(e) => set(i, { high: e.target.value })} />
          <button type="button" aria-label={`Remove input ${i + 1}`} disabled={inputs.length === 1} className="cursor-pointer text-muted-foreground hover:text-destructive disabled:opacity-30" onClick={() => setInputs(inputs.filter((_, k) => k !== i))}>×</button>
        </div>
      ))}
      <div className="flex flex-wrap gap-2 pt-1">
        <Button type="button" size="sm" variant="outline" onClick={() => setInputs([...inputs, { name: "", low: "", high: "" }])}>Add an input</Button>
        <Button type="button" size="sm" variant="ghost" onClick={study.loadExampleInputs}>Fill in an example</Button>
      </div>
    </div>
  );
}

/** The four designs side by side: what they measure and what they cost. */
export function DesignChoice({ study }: { study: Study }) {
  return (
    <div role="radiogroup" aria-label="Method" className="grid gap-2 sm:grid-cols-2">
      {DESIGNS.map((m) => {
        const runs = study.runsFor(m);
        const on = study.method === m;

        return (
          <button key={m} type="button" role="radio" aria-checked={on} onClick={() => study.setMethod(m)} className={`cursor-pointer rounded-lg border p-3 text-left ${on ? "border-primary bg-primary/10" : "border-border bg-card hover:bg-muted"}`}>
            <span className="flex items-baseline justify-between gap-2">
              <span className="font-medium">{FACTS[m].title}</span>
              <span className="text-sm tabular-nums text-primary">{runs === null ? "check the size" : `up to ${plural(runs, "run")}`}</span>
            </span>
            <span className="mt-1 block text-sm text-muted-foreground">{FACTS[m].measures}</span>
          </button>
        );
      })}
    </div>
  );
}

/** How many runs to make. The options are the sizes each design accepts. */
export function SizeChoice({ study }: { study: Study }) {
  const { method, form, setForm } = study;

  if (!method) return null;
  const key = method === "sobol" ? "baseN" : method === "morris" ? "nTrajectories" : method === "kucherenko" ? "nSamples" : "nPerCurve";
  const options = { baseN: ["32", "64", "128", "256", "512", "1024"], nTrajectories: ["10", "20", "50", "100"], nSamples: ["512", "1024", "2048", "4096"], nPerCurve: ["", "513", "1025", "2049"] }[key];

  return (
    <label className="flex flex-wrap items-center gap-2 text-sm">
      Size of the study
      <select className="h-9 rounded-md border border-input bg-background px-2" value={form[key]} onChange={(e) => setForm({ ...form, [key]: e.target.value })}>
        {options.map((o) => (
          <option key={o} value={o}>
            {o === "" ? `${efastDefaultPoints(study.inputs.length)} points per input` : `${o} ${key === "baseN" ? "base samples" : key === "nTrajectories" ? "paths" : key === "nSamples" ? "runs or more" : "points per input"}`}
          </option>
        ))}
      </select>
      <span className="text-muted-foreground">More runs give steadier results.</span>
    </label>
  );
}

export function RunDownloads({ study }: { study: Study }) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button type="button" size="lg" onClick={() => void study.downloadRuns("xlsx")}><Download aria-hidden /> Run table (.xlsx)</Button>
      <Button type="button" size="lg" variant="outline" onClick={() => void study.downloadRuns("csv")}><Download aria-hidden /> .csv</Button>
      <Button type="button" size="lg" variant="ghost" onClick={study.fillExample}>Fill it with the example model</Button>
    </div>
  );
}

