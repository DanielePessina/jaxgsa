/** The user's table, with the use of each column set on the column itself. */

import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import type { GeneratedDesign } from "@/site/model";
import { cellText, isNumber, type RawSheet } from "@/tables/cells";
import { readNumber, type Interpretation, type Role, type TableColumn } from "@/tables/interpret";
import { DistSelect, RangeFields } from "./RangeFields";
import { FIELD, plural, ROLE_EDGE, short } from "./ui";
import type { Study } from "./useStudy";

const PAGE = 50;

/** Wide tables show this many columns at first. Used columns come first. */
const FIRST_COLUMNS = 40;

const BINS = 14;

/** Small histogram of a number column, read from at most 5000 rows. */
function Spark({ sheet, table, column, className }: { sheet: RawSheet; table: Interpretation; column: TableColumn; className: string }) {
  const bins = useMemo(() => {
    const out = Array.from({ length: BINS }, () => 0);
    const span = column.max - column.min;

    if (!(span > 0)) return out;
    const step = Math.max(1, Math.floor(table.dataRows.length / 5000));

    for (let i = 0; i < table.dataRows.length; i += step) {
      const v = readNumber(sheet.rows[table.dataRows[i]][column.index], table.decimalMark);

      if (isNumber(v)) out[Math.min(BINS - 1, Math.floor((BINS * (v - column.min)) / span))]++;
    }

    return out;
  }, [sheet, table, column]);

  const top = Math.max(...bins, 1);

  return (
    <svg viewBox={`0 0 ${BINS * 5} 18`} preserveAspectRatio="none" aria-hidden className={`h-5 w-full ${className}`}>
      {bins.map((n, i) => (
        <rect key={i} x={i * 5} width={4} y={18 - (17 * n) / top} height={(17 * n) / top} fill="currentColor" />
      ))}
    </svg>
  );
}

const ROLE_STYLE = {
  input: "border-primary/60 bg-primary/10 text-primary",
  output: "border-output/60 bg-output/15 text-output-text",
  ignore: "border-border bg-muted text-muted-foreground",
} satisfies Record<Role, string>;

function ColumnHead({ study, sheet, table, column }: { study: Study; sheet: RawSheet; table: Interpretation; column: TableColumn }) {
  const role = study.roles.get(column.index) ?? "ignore";
  const range = study.inputRanges.find((r) => r.index === column.index);
  const guess = study.guesses?.get(column.index);

  return (
    <th scope="col" className={`border-t-4 border-r border-b border-border p-2.5 text-left align-top font-normal ${ROLE_EDGE[role]} ${role === "ignore" ? "bg-muted" : "bg-card"}`}>
      <span className="mb-1.5 flex w-36 items-baseline justify-between gap-2">
        <span className="truncate font-medium" title={column.name}>{column.name}</span>
        <span className="text-xs text-muted-foreground" title="Column in your file">{column.letter}</span>
      </span>
      <select
        aria-label={`Use of ${column.name}`}
        value={role}
        onChange={(e) => study.setRole(column.index, e.target.value === "input" ? "input" : e.target.value === "output" ? "output" : "ignore")}
        className={`h-7 cursor-pointer rounded-full border px-2.5 text-xs font-medium ${ROLE_STYLE[role]}`}
      >
        <option value="input">Input</option>
        <option value="output">Output</option>
        <option value="ignore">Ignored</option>
      </select>
      {role !== "ignore" && column.kind === "number" && (
        <span className="mt-2 block w-36 space-y-1.5">
          <Spark sheet={sheet} table={table} column={column} className={role === "input" ? "text-primary/60" : "text-output/70"} />
          {!range && <span className="block text-xs text-muted-foreground">{short(column.min)} to {short(column.max)}</span>}
        </span>
      )}
      {range && (
        <span className="mt-2 block w-36 space-y-1.5">
          <RangeFields name={column.name} range={range.range} error={range.error} onChange={(next) => study.setRange(column.name, next)} />
          <span className={`block text-xs ${range.guessed && !study.confirmed ? "text-output-text" : "text-muted-foreground"}`}>
            {range.guessed ? (study.confirmed ? "From your table" : "A guess from your table") : "Set by you"}
          </span>
          <DistSelect name={column.name} range={range.range} onChange={(next) => study.setRange(column.name, next)} />
        </span>
      )}
      {(role === "ignore" || column.kind !== "number") && guess?.role === role && (
        <span className="mt-2 block max-w-36 text-xs text-muted-foreground">{guess.reason}</span>
      )}
    </th>
  );
}

const PLACE = { input: 0, output: 1, ignore: 2 } satisfies Record<Role, number>;

export interface RowTarget {
  row: number;
}

export function DataGrid({ study, target }: { study: Study; target: RowTarget | null }) {
  const { sheet, table, roles } = study;
  const [at, setAt] = useState(0);
  const [wide, setWide] = useState(false);
  const body = useRef<HTMLTableSectionElement>(null);

  // A click on a problem opens the page of rows that holds it.
  useEffect(() => {
    if (!target || !table) return;
    const i = table.dataRows.indexOf(target.row);

    if (i >= 0) setAt(Math.floor(i / PAGE) * PAGE);

    const frame = requestAnimationFrame(() => {
      const head = body.current?.querySelector<HTMLElement>(`[data-row="${target.row}"]`);
      head?.scrollIntoView({ block: "center" });
      head?.focus();
    });

    return () => cancelAnimationFrame(frame);
  }, [target, table]);

  // A new table starts at its first row.
  useEffect(() => setAt(0), [sheet]);

  if (!sheet || !table) return null;
  const from = at < table.dataRows.length ? at : 0;
  const rows = table.dataRows.slice(from, from + PAGE);

  // Used columns come first, so they are in view. The letters show where each one was.
  const sorted = [...table.columns].sort(
    (a, b) => PLACE[roles.get(a.index) ?? "ignore"] - PLACE[roles.get(b.index) ?? "ignore"] || a.index - b.index,
  );

  const columns = wide ? sorted : sorted.slice(0, FIRST_COLUMNS);
  const out = new Set(study.leaveOut ? study.rowProblems.map((p) => p.row) : []);

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card">
      <div role="region" aria-label="Your table" tabIndex={0} className="max-h-[64vh] overflow-auto outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <table className="border-separate border-spacing-0 text-sm">
          <thead className="sticky top-0 z-20">
            <tr>
              <th scope="col" className="sticky left-0 z-10 border-r border-b border-border bg-muted px-2 text-xs font-normal text-muted-foreground">Row</th>
              {columns.map((c) => <ColumnHead key={c.index} study={study} sheet={sheet} table={table} column={c} />)}
            </tr>
          </thead>
          <tbody ref={body}>
            {rows.map((r) => (
              <tr key={r} className={out.has(r) ? "text-muted-foreground line-through" : ""}>
                <th scope="row" tabIndex={-1} data-row={r} className="sticky left-0 z-10 border-r border-b border-border bg-muted px-2 text-right text-xs font-normal text-muted-foreground tabular-nums outline-none focus:bg-primary focus:text-primary-foreground">
                  {r + 1}
                </th>
                {columns.map((c) => {
                  const cell = sheet.rows[r][c.index];
                  const role = roles.get(c.index);
                  const used = role === "output" || (role === "input" && !study.design);
                  const bad = used && !isNumber(readNumber(cell, table.decimalMark));

                  const full = cellText(cell);

                  return (
                    <td
                      key={c.index}
                      title={full.length > 10 ? full : undefined}
                      className={`max-w-40 truncate border-r border-b border-border/60 px-2.5 py-1 ${c.kind === "number" ? "text-right tabular-nums" : ""} ${
                        role === "ignore" ? "bg-muted/40 text-muted-foreground" : ""
                      } ${bad ? "bg-destructive/15 font-medium text-destructive-text" : ""}`}
                    >
                      {(isNumber(cell) && full.length > 10 ? Number(cell.toPrecision(6)) : full) || (bad ? "blank" : full)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border px-3 py-2 text-sm text-muted-foreground">
        <span>
          {plural(table.dataRows.length, "row")}
          {rows.length > 0 && `, showing ${from + 1} to ${from + rows.length}`}
        </span>
        <span className="flex flex-wrap gap-2">
          {sorted.length > FIRST_COLUMNS && (
            <Button type="button" size="sm" variant="ghost" onClick={() => setWide(!wide)}>
              {wide ? `Show the first ${FIRST_COLUMNS} columns` : `Show all ${sorted.length} columns`}
            </Button>
          )}
          <Button type="button" size="sm" variant="outline" disabled={from === 0} onClick={() => setAt(from - PAGE)}>Previous rows</Button>
          <Button type="button" size="sm" variant="outline" disabled={from + PAGE >= table.dataRows.length} onClick={() => setAt(from + PAGE)}>Next rows</Button>
        </span>
      </div>
    </div>
  );
}

/** The use of every column in words, because a wide table hides some of them. */
export function ColumnSummary({ study }: { study: Study }) {
  const named = (role: Role) => (study.table?.columns ?? []).filter((c) => study.roles.get(c.index) === role).map((c) => c.name);

  const text = (names: string[]) => (names.length > 8 ? `${names.slice(0, 7).join(", ")} and ${names.length - 7} more` : names.join(", ") || "none");
  const parts: [string, string[]][] = [["Inputs", named("input")], ["Outputs", named("output")], ["Ignored", named("ignore")]];

  return (
    <dl className="flex flex-wrap gap-x-6 gap-y-1 text-sm">
      {parts.map(([label, names]) => (
        <div key={label} className="flex min-w-0 gap-1.5">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="font-medium break-words">{text(names)}</dd>
        </div>
      ))}
    </dl>
  );
}

/** How the file was read: sheet, header row, decimal mark. */
export function ReadingOptions({ study }: { study: Study }) {
  const { raw, table, sheet } = study;

  if (!raw || !table || !sheet) return null;

  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
      {raw.sheets.length > 1 && (
        <label className="flex items-center gap-2">
          Sheet
          <select aria-label="Sheet" className={`${FIELD} max-w-48 cursor-pointer`} value={study.sheetIndex} onChange={(e) => study.setSheet(Number(e.target.value))}>
            {raw.sheets.map((s, i) => <option key={s.name} value={i}>{s.name}{s.hidden ? " (hidden)" : ""}</option>)}
          </select>
        </label>
      )}
      <label className="flex items-center gap-2">
        Column names are in row
        <select aria-label="Column names are in row" className={`${FIELD} cursor-pointer`} value={table.headerRow ?? -1} onChange={(e) => study.setHeaderRow(Number(e.target.value) < 0 ? null : Number(e.target.value))}>
          <option value={-1}>none</option>
          {sheet.rows.slice(0, Math.max(30, (table.headerRow ?? 0) + 1)).map((_, i) => <option key={i} value={i}>{i + 1}</option>)}
        </select>
      </label>
      {raw.format === "text" && (
        <label className="flex items-center gap-2">
          Decimals
          <select aria-label="Decimals" className={`${FIELD} cursor-pointer`} value={table.decimalMark} onChange={(e) => study.setDecimalMark(e.target.value === "comma" ? "comma" : "point")}>
            <option value="point">1.5</option>
            <option value="comma">1,5</option>
          </select>
        </label>
      )}
    </div>
  );
}

/** The run table before it is filled in. */
export function RunsGrid({ design, outputs }: { design: GeneratedDesign; outputs: string[] }) {
  const D = design.nParams;
  const names = design.problem.names.slice(0, FIRST_COLUMNS);
  const shown = Math.min(design.nRuns, 12);

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card">
      <div role="region" aria-label="Run table preview" tabIndex={0} className="overflow-auto outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <table className="w-full border-separate border-spacing-0 text-sm">
          <thead className="text-left">
            <tr>
              <th scope="col" className="border-t-4 border-r border-b border-border border-t-transparent bg-muted p-2.5 font-normal text-muted-foreground">run_id</th>
              {names.map((n) => <th key={n} scope="col" className={`border-t-4 border-r border-b border-border p-2.5 font-medium ${ROLE_EDGE.input}`}>{n}</th>)}
              {outputs.map((n) => <th key={n} scope="col" className={`border-t-4 border-r border-b border-border p-2.5 font-medium ${ROLE_EDGE.output}`}>{n}</th>)}
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: shown }, (_, r) => (
              <tr key={r}>
                <th scope="row" className="border-r border-b border-border bg-muted px-2.5 py-1 text-right font-normal text-muted-foreground tabular-nums">{r}</th>
                {names.map((n, j) => <td key={n} className="border-r border-b border-border/60 px-2.5 py-1 text-right tabular-nums">{short(design.samples[r * D + j])}</td>)}
                {outputs.map((n) => <td key={n} className="border-r border-b border-border/60 bg-output/10 px-2.5 py-1 text-muted-foreground">you fill this in</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="border-t border-border px-3 py-2 text-sm text-muted-foreground">
        The first {shown} of {plural(design.nRuns, "run")}, rounded for reading. The download has all of them in full
        {D > FIRST_COLUMNS ? `, with all ${D} inputs` : ""}.
      </p>
    </div>
  );
}
