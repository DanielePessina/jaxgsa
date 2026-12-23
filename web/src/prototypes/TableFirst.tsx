/** Direction 1: the table is the page. Roles, ranges and problems sit on the columns. */

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { cellText, isNumber, type Cell } from "@/tables/cells";
import { readNumber, type Role } from "@/tables/interpret";
import {
  Cautions, DesignChoice, DropZone, ErrorNote, FACTS, InputsForm, Notes, plural, Problems, RangeFields,
  ReadingOptions, Results, RoleSelect, RunDownloads, short, SizeChoice, Spark,
} from "./parts";
import type { Study } from "./useStudy";

const PAGE = 40;

const EDGE = { input: "border-t-primary", output: "border-t-amber-500", ignore: "border-t-transparent" } satisfies Record<Role, string>;

function Grid({ study, at, setAt }: { study: Study; at: number; setAt: (n: number) => void }) {
  const { sheet, table, roles } = study;

  if (!sheet || !table) return null;
  const rows = table.dataRows.slice(at, at + PAGE);
  const place = { input: 0, output: 1, ignore: 2 };

  // Used columns come first, so they are in view. The letters show where each one was.
  const columns = [...table.columns].sort(
    (a, b) => place[roles.get(a.index) ?? "ignore"] - place[roles.get(b.index) ?? "ignore"] || a.index - b.index,
  );

  const out = new Set(study.leaveOut ? study.rowProblems.map((p) => p.row) : []);

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="max-h-[70vh] overflow-auto">
        <table className="border-separate border-spacing-0 text-sm">
          <thead className="sticky top-0 z-10 bg-card">
            <tr>
              <th className="sticky left-0 z-10 border-b border-r border-border bg-muted px-2 text-xs font-normal text-muted-foreground">Row</th>
              {columns.map((c) => {
                const role = roles.get(c.index) ?? "ignore";

                return (
                  <th key={c.index} scope="col" className={`min-w-36 border-b border-r border-t-4 border-border p-2.5 text-left align-top font-normal ${EDGE[role]} ${role === "ignore" ? "bg-muted/50" : ""}`}>
                    <span className="mb-1.5 block max-w-52 truncate font-medium" title={c.name}>{c.name} <span className="text-xs text-muted-foreground">{c.letter}</span></span>
                    <RoleSelect column={c} role={role} onChange={(r) => study.setRole(c.index, r)} />
                    {role === "input" && c.kind === "number" ? (
                      <span className="mt-2 block w-44 space-y-1.5">
                        <Spark sheet={sheet} table={table} column={c} />
                        {!study.design && <RangeFields study={study} name={c.name} />}
                      </span>
                    ) : role === "output" && c.kind === "number" ? (
                      <span className="mt-2 block w-36 space-y-1.5">
                        <Spark sheet={sheet} table={table} column={c} className="text-amber-600/70" />
                        <span className="block py-1.5 text-xs text-muted-foreground">{short(c.min)} to {short(c.max)}</span>
                      </span>
                    ) : (
                      <span className="mt-2 block max-w-44 text-xs text-muted-foreground">{study.guesses.get(c.index)?.role === role ? study.guesses.get(c.index)?.reason : "your choice"}</span>
                    )}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r} className={out.has(r) ? "text-muted-foreground line-through opacity-60" : ""}>
                <th scope="row" className="sticky left-0 border-b border-r border-border bg-muted px-2 text-right text-xs font-normal tabular-nums text-muted-foreground">{r + 1}</th>
                {columns.map((c) => {
                  const cell: Cell | undefined = sheet.rows[r][c.index];
                  const role = roles.get(c.index);
                  const bad = role !== "ignore" && !isNumber(readNumber(cell, table.decimalMark));

                  return (
                    <td key={c.index} className={`max-w-52 truncate border-b border-r border-border/60 px-2.5 py-1 ${isNumber(cell ?? null) || c.kind === "number" ? "text-right tabular-nums" : ""} ${role === "ignore" ? "bg-muted/30 text-muted-foreground" : ""} ${bad ? "bg-destructive/15 font-medium text-destructive" : ""}`}>
                      {cellText(cell) || (bad ? "blank" : "")}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex items-center justify-between gap-3 border-t border-border px-3 py-2 text-sm text-muted-foreground">
        <span>{plural(table.dataRows.length, "row")}, showing {at + 1} to {Math.min(at + PAGE, table.dataRows.length)}</span>
        <span className="flex gap-2">
          <Button type="button" size="sm" variant="outline" disabled={at === 0} onClick={() => setAt(Math.max(0, at - PAGE))}>Previous</Button>
          <Button type="button" size="sm" variant="outline" disabled={at + PAGE >= table.dataRows.length} onClick={() => setAt(at + PAGE)}>Next</Button>
        </span>
      </div>
    </div>
  );
}

function RunsGrid({ study }: { study: Study }) {
  const { design, recipe } = study;

  if (!design || !recipe) return null;
  const D = design.nParams;

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="max-h-[50vh] overflow-auto">
        <table className="w-full border-separate border-spacing-0 text-sm">
          <thead className="sticky top-0 bg-card text-left">
            <tr>
              <th className="border-b border-r border-border bg-muted p-2.5 font-normal text-muted-foreground">run_id</th>
              {design.problem.names.map((n) => <th key={n} className="border-b border-r border-t-4 border-border border-t-primary p-2.5 font-medium">{n}</th>)}
              {recipe.outputs.map((n) => <th key={n} className="border-b border-t-4 border-border border-t-amber-500 p-2.5 font-medium">{n}</th>)}
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: Math.min(design.nRuns, 12) }, (_, r) => (
              <tr key={r}>
                <td className="border-b border-r border-border bg-muted px-2.5 py-1 text-right tabular-nums text-muted-foreground">{r}</td>
                {Array.from({ length: D }, (_, j) => <td key={j} className="border-b border-r border-border/60 px-2.5 py-1 text-right tabular-nums">{short(design.samples[r * D + j])}</td>)}
                <td className="border-b border-border/60 bg-amber-500/10 px-2.5 py-1 text-muted-foreground">you fill this in</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="border-t border-border px-3 py-2 text-sm text-muted-foreground">The first 12 of {plural(design.nRuns, "run")}.</p>
    </div>
  );
}

export function TableFirst({ study }: { study: Study }) {
  const [at, setAt] = useState(0);
  const { table, design, raw } = study;

  if (study.kind === null) {
    return (
      <div className="mx-auto max-w-5xl space-y-5 py-8">
        <h1 className="text-3xl font-medium tracking-tight">Find which inputs move your result.</h1>
        <DropZone big study={study} title="Drop a table with your inputs and results" />
        <ErrorNote study={study} />
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <Button type="button" variant="outline" size="lg" onClick={study.loadExampleTable}>Open an example table</Button>
          <Button type="button" variant="outline" size="lg" onClick={() => study.setKind("runs")}>No results yet? Make a run table</Button>
        </div>
        <p className="text-sm text-muted-foreground">Your table stays in this browser. Nothing is sent anywhere.</p>
      </div>
    );
  }

  if (study.kind === "runs" && !design) {
    return (
      <div className="mx-auto max-w-5xl space-y-6 py-6">
        <h1 className="text-2xl font-medium tracking-tight">Make a table of runs for your model</h1>
        <div className="grid gap-8 lg:grid-cols-2">
          <div className="space-y-4">
            <InputsForm study={study} />
            <label className="block space-y-1 text-sm">
              <span className="text-xs text-muted-foreground">Result your model gives</span>
              <input className="h-9 w-full rounded-md border border-input bg-background px-2" placeholder="Yield (%)" value={study.outputName} onChange={(e) => study.setOutputName(e.target.value)} />
            </label>
          </div>
          <div className="space-y-4">
            <DesignChoice study={study} />
            <SizeChoice study={study} />
          </div>
        </div>
        <ErrorNote study={study} />
        <div className="flex items-center gap-3">
          <Button type="button" size="lg" disabled={study.inputProblem !== null || study.method === null} onClick={study.createDesign}>Make the run table</Button>
          <span className="text-sm text-muted-foreground">{study.inputProblem ?? (study.method === null ? "Choose a method." : "")}</span>
        </div>
      </div>
    );
  }

  return (
    <div className="grid gap-5 py-5 xl:grid-cols-[minmax(0,1fr)_25rem]">
      <div className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h1 className="text-xl font-medium">{raw ? raw.source : `${design ? FACTS[design.method].title : ""} run table`}</h1>
          <ReadingOptions study={study} />
        </div>
        <Notes study={study} />
        {raw ? <Grid study={study} at={at} setAt={setAt} /> : <RunsGrid study={study} />}
      </div>
      <aside className="space-y-4 xl:sticky xl:top-16 xl:self-start">
        <ErrorNote study={study} />
        {design && !raw && (
          <>
            <p className="text-sm">Run your model once per row and write the result in the last column. Keep the run_id column.</p>
            <RunDownloads study={study} />
            <DropZone study={study} title="Drop the filled-in table" />
          </>
        )}
        {table && (
          <Problems study={study} onShowRow={(r) => setAt(Math.floor(table.dataRows.indexOf(r) / PAGE) * PAGE)} />
        )}
        {study.data && !study.confirmed && (
          <div className="space-y-3 rounded-xl border-2 border-primary p-4 text-sm">
            <p className="text-base font-medium">Are these the ranges you want to study?</p>
            <p>The range of each input is a guess: the lowest and highest value in your table. Change it above the column if your input can really go further. PCE, Shapley and PAWN results depend on it.</p>
            <ul className="space-y-0.5 tabular-nums">
              {study.data.inputNames.map((n) => (
                <li key={n} className="flex justify-between gap-3"><span className="truncate">{n}</span><span className="shrink-0">{study.rangeOf(n).low} to {study.rangeOf(n).high}</span></li>
              ))}
            </ul>
            <div className="flex flex-wrap gap-2">
              <Button type="button" disabled={study.problem === null} onClick={() => study.setConfirmed(true)}>Use these ranges</Button>
              <Button type="button" variant="outline" onClick={study.roundRanges}>Round outward</Button>
            </div>
          </div>
        )}
        <Cautions study={study} />
        {(study.confirmed || (design && raw)) && study.problem && (
          <div className="rounded-xl border border-border bg-card p-4"><Results study={study} compact /></div>
        )}
      </aside>
    </div>
  );
}
