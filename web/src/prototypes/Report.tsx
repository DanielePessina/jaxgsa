/** Direction 3: a written report that fills itself in. Every guess is a word you can change. */

import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import {
  Cautions, DesignChoice, DropZone, ErrorNote, FACTS, InputsForm, Notes, plural, Problems, RangeFields,
  ReadingOptions, Results, ROLE_STYLE, RunDownloads, SizeChoice,
} from "./parts";
import type { Study } from "./useStudy";

/** The columns of one role as words in a sentence. A click removes one, the list adds one. */
function ColumnWords({ study, role }: { study: Study; role: "input" | "output" }) {
  const columns = study.table?.columns ?? [];
  const mine = columns.filter((c) => study.roles.get(c.index) === role);
  const free = columns.filter((c) => study.roles.get(c.index) !== role && c.kind === "number" && !c.constant);

  return (
    <span className="inline-flex flex-wrap items-center gap-1.5 align-middle">
      {mine.map((c) => (
        <button key={c.index} type="button" title="Leave out" aria-label={`Leave out ${c.name}`} onClick={() => study.setRole(c.index, "ignore")} className={`cursor-pointer rounded-md border px-2 py-0.5 text-base ${ROLE_STYLE[role]}`}>
          {c.name} <span aria-hidden>×</span>
        </button>
      ))}
      {free.length > 0 && (
        <select aria-label={`Add an ${role}`} value="" onChange={(e) => study.setRole(Number(e.target.value), role)} className="h-8 rounded-md border border-dashed border-input bg-transparent px-1.5 text-sm text-muted-foreground">
          <option value="" disabled>add…</option>
          {free.map((c) => <option key={c.index} value={c.index}>{c.name}</option>)}
        </select>
      )}
    </span>
  );
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-4 border-t border-border pt-6">
      <h2 className="text-sm font-medium text-muted-foreground">{title}</h2>
      {children}
    </section>
  );
}

export function Report({ study }: { study: Study }) {
  const { table, raw, design, data, kind } = study;
  const ignored = (table?.columns ?? []).filter((c) => study.roles.get(c.index) === "ignore");
  const draft = !design && !study.confirmed;

  return (
    <article className="mx-auto max-w-3xl space-y-7 py-10">
      <h1 className="text-3xl font-medium tracking-tight">{raw ? `What moves the results in ${raw.source}` : "Which inputs move your result?"}</h1>
      <ErrorNote study={study} />

      {kind === null && (
        <>
          <DropZone big study={study} title="Drop a table and read the answer" />
          <p className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
            <Button type="button" variant="outline" onClick={study.loadExampleTable}>Open an example table</Button>
            <Button type="button" variant="outline" onClick={() => study.setKind("runs")}>I have no results yet</Button>
            Your table stays in this browser.
          </p>
        </>
      )}

      {kind === "runs" && !raw && (
        <>
          <Part title="1. The inputs and their ranges"><InputsForm study={study} /></Part>
          <Part title="2. The result">
            <input aria-label="Result name" className="h-9 w-full max-w-sm rounded-md border border-input bg-background px-2" placeholder="Yield (%)" value={study.outputName} onChange={(e) => study.setOutputName(e.target.value)} />
          </Part>
          <Part title="3. The method and the number of runs"><DesignChoice study={study} /><SizeChoice study={study} />
            <Button type="button" size="lg" disabled={study.inputProblem !== null || !study.method} onClick={study.createDesign}>{design ? "Make it again" : "Make the run table"}</Button>
          </Part>
          {design && (
            <Part title="4. Run your model">
              <p>Your model must run {design.nRuns.toLocaleString("en")} times, once per row. Write each result in the last column and keep the run_id column.</p>
              <RunDownloads study={study} />
              <DropZone study={study} title="Drop the filled-in table" />
            </Part>
          )}
        </>
      )}

      {table && raw && (
        <>
          <p className="text-lg leading-loose">
            {design ? (
              <>This table holds {plural(study.usableRuns.length, "run")} of a {FACTS[design.method].title} study with {plural(design.nParams, "input")}: {design.problem.names.join(", ")}.</>
            ) : (
              <>
                The table has <strong className="font-medium">{plural(table.dataRows.length, "row")}</strong>. You changed <ColumnWords study={study} role="input" /> and measured <ColumnWords study={study} role="output" />.
                {ignored.length > 0 && <span className="text-muted-foreground"> Not used: {ignored.map((c) => c.name).join(", ")}.</span>}
              </>
            )}
          </p>
          <Notes study={study} />
          <Problems study={study} />
          {(data || design) && (
            <Part title="Results">
              {draft && study.results.length > 0 && (
                <p className="rounded-lg border-2 border-dashed border-amber-600/60 bg-amber-500/10 px-4 py-3 text-sm">
                  <strong className="font-medium">Draft.</strong> The ranges below are guesses from your table. Check them, then confirm.
                </p>
              )}
              <Results study={study} />
            </Part>
          )}
          {data && (
            <Part title="Ranges behind these results">
              <p className="text-sm">PCE, Shapley and PAWN results depend on how far each input can go. These are the lowest and highest values in your table.</p>
              <div className="space-y-2">
                {data.inputNames.map((n) => <div key={n} className="grid items-center gap-2 sm:grid-cols-[1fr_15rem]"><span>{n}</span><RangeFields study={study} name={n} /></div>)}
              </div>
              <div className="flex flex-wrap gap-2">
                {draft ? <Button type="button" disabled={!study.problem} onClick={() => study.setConfirmed(true)}>Confirm these ranges</Button> : <span className="py-1 text-sm text-primary">Ranges confirmed ✓</span>}
                <Button type="button" variant="outline" onClick={study.roundRanges}>Round outward</Button>
              </div>
              <Cautions study={study} />
            </Part>
          )}
          <Part title="How the table was read"><ReadingOptions study={study} /></Part>
        </>
      )}
    </article>
  );
}
