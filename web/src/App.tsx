/** The page: a start screen, a study form, or the table with its results beside it. */

import { useEffect, useRef, useState } from "react";
import { Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ThemeToggle } from "@/site/ThemeToggle";
import { clearPersistedSession } from "@/site/session";
import { AddTable, FileButton, useAnywhere } from "@/studio/AddTable";
import { ColumnSummary, DataGrid, ReadingOptions, RunsGrid, type RowTarget } from "@/studio/DataGrid";
import { factsOf, METHOD_FACTS } from "@/studio/methodFacts";
import { Cautions, ErrorNote, Problems } from "@/studio/Problems";
import { Results } from "@/studio/Results";
import { Setup } from "@/studio/Setup";
import { StartScreen } from "@/studio/StartScreen";
import { StudyForm } from "@/studio/StudyForm";
import { Box, plural } from "@/studio/ui";
import { useStudy, type Study } from "@/studio/useStudy";
import { createWorkerEngine } from "@/studio/workerEngine";

const engine = createWorkerEngine();

function Notes({ study }: { study: Study }) {
  const notes = [
    ...(study.raw?.notes ?? []),
    ...(study.table?.notes ?? []),
    ...(study.table?.decimalUnclear ? ["Some numbers can be read with either decimal mark. Check the Decimals setting."] : []),
    ...(study.match?.notes ?? []),
  ];

  return notes.length === 0 ? null : <p className="text-sm text-muted-foreground">{notes.join(" ")}</p>;
}

function TakeAway({ study }: { study: Study }) {
  return (
    <>
      <Box tone="ask">
        <h2 className="text-base font-medium">1. Download the run table</h2>
        <div className="flex flex-wrap gap-2">
          <Button type="button" size="lg" onClick={() => study.downloadRuns("xlsx")}><Download aria-hidden /> Excel</Button>
          <Button type="button" size="lg" variant="outline" onClick={() => study.downloadRuns("csv")}><Download aria-hidden /> CSV</Button>
        </div>
        <h2 className="text-base font-medium">2. Run your model once per row</h2>
        <p>Write each result in the same row. Keep the run_id column. You can sort the rows and add columns.</p>
        <h2 className="text-base font-medium">3. Bring the table back</h2>
        <AddTable study={study} title="Drop the filled-in table here" />
        <p className="text-muted-foreground">You can close this page in between. The Excel file remembers the study, and so does this browser.</p>
      </Box>
      {study.example && (
        <Box>
          <p>This is the {study.example.label} example. The studio can run its model for you.</p>
          <Button type="button" variant="outline" onClick={study.fillExample}>Fill in the results</Button>
        </Box>
      )}
    </>
  );
}

function TableScreen({ study }: { study: Study }) {
  const [target, setTarget] = useState<RowTarget | null>(null);
  const { raw, design, recipe } = study;
  /** The run table came back without results. */
  const waiting = design !== null && study.table !== null && study.unfilled;
  const busyOrDone = study.progress !== null || study.results.length > 0;

  // The button that starts a run goes away, so focus moves on to the results.
  useEffect(() => {
    if (busyOrDone) document.getElementById("results-heading")?.focus();
  }, [busyOrDone]);

  return (
    <div className="grid items-start gap-5 py-5 xl:grid-cols-[minmax(0,1fr)_27rem]">
      <div className="min-w-0 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
          <h1 tabIndex={-1} className="min-w-0 text-xl font-medium break-words outline-none">
            {raw ? raw.source : `${design ? METHOD_FACTS[design.method].title : ""} run table`}
          </h1>
          <span className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <ReadingOptions study={study} />
            {raw && !waiting && <FileButton study={study} label="Replace this table">Replace the table</FileButton>}
          </span>
        </div>
        {design && (
          <p className="text-sm text-muted-foreground">
            {METHOD_FACTS[design.method].title} study: {plural(design.nParams, "input")}, {plural(design.nRuns, "run")}.{" "}
            <button type="button" className="cursor-pointer text-primary underline underline-offset-4" onClick={raw ? study.clearTable : study.editStudy}>
              {raw ? "Back to the empty run table" : "Change the study"}
            </button>
          </p>
        )}
        {raw && <ColumnSummary study={study} />}
        <Notes study={study} />
        {raw ? <DataGrid study={study} target={target} /> : design && recipe && <RunsGrid design={design} outputs={recipe.outputs} />}
      </div>
      <aside aria-label="Study" className="min-w-0 space-y-4 max-xl:max-w-2xl">
        <ErrorNote study={study} />
        {raw ? (
          <>
            {!busyOrDone && <Problems study={study} onShowRow={(row) => setTarget({ row })} />}
            {waiting && <AddTable study={study} title="Drop the filled-in table here" />}
            <Cautions study={study} />
            <Results study={study} />
            {busyOrDone && <Problems study={study} onShowRow={(row) => setTarget({ row })} />}
            {busyOrDone ? (
              <details>
                <summary className="cursor-pointer text-sm font-medium text-primary">Methods and settings</summary>
                <div className="mt-3"><Setup study={study} /></div>
              </details>
            ) : (
              <Setup study={study} />
            )}
          </>
        ) : (
          <TakeAway study={study} />
        )}
      </aside>
    </div>
  );
}

/** One sentence for screen readers whenever the state of the page changes. */
function statusText(study: Study): string {
  if (study.opening) return `Opening ${study.opening}.`;

  if (study.making) return "Making the run table.";

  if (study.progress) return `Computing ${factsOf(study.progress.method)?.title}, method ${study.progress.step + 1} of ${study.progress.steps}.`;

  if (study.results.length > 0) return `Results are ready for ${plural(study.results.length, "method")}.`;

  if (study.raw && study.table) return `Opened ${study.raw.source}: ${plural(study.table.dataRows.length, "row")}, ${plural(study.table.columns.length, "column")}.`;

  return study.design ? `The run table has ${plural(study.design.nRuns, "run")}.` : "";
}

export default function App() {
  const study = useStudy(engine);
  const main = useRef<HTMLElement>(null);
  const screen = study.raw ? `table:${study.raw.source}` : study.design ? "runs" : study.kind === "runs" ? "form" : "start";
  const shown = useRef(screen);

  useAnywhere(study, screen !== "form");

  // Move focus with the page, so keyboard and screen reader users follow it.
  useEffect(() => {
    if (shown.current === screen) return;
    shown.current = screen;
    main.current?.querySelector<HTMLElement>("h1")?.focus();
    window.scrollTo({ top: 0 });
  }, [screen]);

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b border-border/60">
        <div className="mx-auto flex max-w-[1760px] flex-wrap items-center justify-between gap-3 px-5 py-3">
          <span className="flex items-baseline gap-2">
            <span className="text-lg font-semibold tracking-tight">jaxgsa</span>
            <span className="text-sm text-muted-foreground">studio</span>
          </span>
          <div className="flex items-center gap-3">
            {screen !== "start" && <Button type="button" variant="outline" onClick={study.reset}>Start over</Button>}
            <a href="https://danielepessina.github.io/jaxgsa" target="_blank" rel="noreferrer" className="text-sm text-muted-foreground hover:text-foreground">
              Documentation
            </a>
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main ref={main} className="mx-auto w-full max-w-[1760px] grow px-5">
        <p role="status" className="sr-only">{statusText(study)}</p>
        {screen === "start" ? <StartScreen study={study} /> : screen === "form" ? <StudyForm study={study} /> : <TableScreen study={study} />}
      </main>
      <footer className="border-t border-border/60">
        <div className="mx-auto flex max-w-[1760px] flex-wrap items-center justify-between gap-3 px-5 py-4 text-sm text-muted-foreground">
          <span>Everything runs in this browser. Your data is not sent anywhere.</span>
          <span className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              className="cursor-pointer underline underline-offset-4 hover:text-foreground"
              onClick={() => {
                clearPersistedSession();
                window.location.reload();
              }}
            >
              Forget my saved study
            </button>
            <span>
              Python package: <code className="font-mono">pip install jaxgsa</code> ({__JAXGSA_VERSION__})
            </span>
          </span>
        </div>
      </footer>
    </div>
  );
}
