/** Direction 2: one question on the screen at a time, with the answers so far beside it. */

import { useEffect, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import {
  Cautions, DesignChoice, DropZone, ErrorNote, FACTS, InputsForm, Notes, plural, Problems, RangeFields,
  ReadingOptions, Results, ROLE_LABEL, ROLE_STYLE, RunDownloads, short, SizeChoice,
} from "./parts";
import type { Study } from "./useStudy";

interface Step {
  id: string;
  title: string;
  help?: string;
  /** The answer, shown in the list once given. */
  answer: string;
  /** Why the user cannot go on yet, or null. */
  blocked: string | null;
  body: ReactNode;
}

function Columns({ study }: { study: Study }) {
  const { table, roles, guesses } = study;

  return (
    <ul className="divide-y divide-border rounded-xl border border-border bg-card">
      {(table?.columns ?? []).map((c) => (
        <li key={c.index} className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
          <span className="min-w-48 flex-1">
            <span className="block font-medium">{c.name}</span>
            <span className="block truncate text-sm text-muted-foreground">
              {c.kind === "number" ? `${short(c.min)} to ${short(c.max)}` : c.examples.slice(0, 3).join(", ")}
              {roles.get(c.index) === "ignore" ? ` · ${guesses.get(c.index)?.reason ?? ""}` : ""}
            </span>
          </span>
          <span role="group" aria-label={`Use of column ${c.name}`} className="flex gap-1">
            {(["input", "output", "ignore"] as const).map((r) => (
              <button key={r} type="button" aria-pressed={roles.get(c.index) === r} onClick={() => study.setRole(c.index, r)} className={`cursor-pointer rounded-full border px-3 py-1.5 text-sm ${roles.get(c.index) === r ? ROLE_STYLE[r] : "border-transparent text-muted-foreground hover:bg-muted"}`}>
                {ROLE_LABEL[r]}
              </button>
            ))}
          </span>
        </li>
      ))}
    </ul>
  );
}

function names(study: Study, role: "input" | "output"): string {
  return (study.table?.columns ?? []).flatMap((c) => (study.roles.get(c.index) === role ? [c.name] : [])).join(", ");
}

function dataSteps(study: Study): Step[] {
  const { rowProblems, table } = study;

  return [
    {
      id: "file", title: "Add your table", help: "One row per run, with the inputs and the results side by side.",
      answer: study.raw?.source ?? "", blocked: study.raw ? null : "Add a table to go on.",
      body: (
        <div className="space-y-3">
          <DropZone big study={study} title="Drop your table here" />
          <Button type="button" variant="outline" onClick={study.loadExampleTable}>Use an example table</Button>
        </div>
      ),
    },
    {
      id: "columns", title: "Which columns did you change, and which did you measure?",
      help: "Inputs are what you change. Outputs are what you measure. This is a first guess from the names and values.",
      answer: `${names(study, "input")} → ${names(study, "output")}`, blocked: study.columnProblems[0] ?? null,
      body: <div className="space-y-4"><ReadingOptions study={study} /><Notes study={study} /><Columns study={study} /></div>,
    },
    ...(rowProblems.length > 0
      ? [{
          id: "rows", title: `${plural(rowProblems.length, "row")} need${rowProblems.length === 1 ? "s" : ""} a decision`,
          answer: study.leaveOut ? `${rowProblems.length} of ${table?.dataRows.length} rows left out` : "",
          blocked: study.leaveOut ? null : "Leave the rows out, or correct the file and add it again.",
          body: <Problems study={study} />,
        }]
      : []),
    {
      id: "ranges", title: "How far can each input go?",
      help: "These are the lowest and highest values in your table. They are a guess: your input may be able to go further. PCE, Shapley and PAWN results depend on the ranges.",
      answer: study.confirmed ? "Ranges confirmed" : "", blocked: study.problem ? null : "Give every input a low and a high value.",
      body: (
        <div className="space-y-4">
          <div className="divide-y divide-border rounded-xl border border-border bg-card">
            {(study.data?.inputNames ?? []).map((n) => (
              <div key={n} className="grid items-center gap-2 px-4 py-3 sm:grid-cols-[1fr_15rem]"><span className="font-medium">{n}</span><RangeFields study={study} name={n} /></div>
            ))}
          </div>
          <Button type="button" variant="outline" onClick={study.roundRanges}>Round outward to simple numbers</Button>
          <Cautions study={study} />
        </div>
      ),
    },
    { id: "results", title: "Results", answer: "", blocked: null, body: <Results study={study} /> },
  ];
}

function runSteps(study: Study): Step[] {
  const { design } = study;

  return [
    { id: "inputs", title: "Which inputs do you want to test?", help: "Give each input the lowest and highest value it can take.", answer: plural(study.inputs.length, "input"), blocked: study.inputProblem, body: <InputsForm study={study} /> },
    {
      id: "output", title: "What result does your model give?", help: "One name is enough. You can add more result columns later in the table.", answer: study.outputName || "y", blocked: null,
      body: <input aria-label="Result name" className="h-11 w-full max-w-sm rounded-md border border-input bg-background px-3 text-base" placeholder="Yield (%)" value={study.outputName} onChange={(e) => study.setOutputName(e.target.value)} />,
    },
    {
      id: "method", title: "What do you want to measure?", help: "Each method needs its own set of runs, so choose before you run anything.",
      answer: study.method ? `${FACTS[study.method].title}${design ? `, ${plural(design.nRuns, "run")}` : ""}` : "", blocked: study.method ? null : "Choose one to go on.",
      body: <div className="space-y-4"><DesignChoice study={study} /><SizeChoice study={study} /></div>,
    },
    {
      id: "download", title: `Run your model ${design ? `${design.nRuns.toLocaleString("en")} times` : ""}`,
      help: "Each row of this table is one run. Write the result in the last column. Keep the run_id column. You can close this page: the Excel file remembers the study.",
      answer: "Run table made", blocked: null, body: <RunDownloads study={study} />,
    },
    {
      id: "return", title: "Bring the table back", help: "The rows can be in any order.", answer: study.raw?.source ?? "",
      blocked: study.raw ? (study.problem && study.results.length === 0 && !study.running ? "Solve the points above to go on." : null) : "Add the filled-in table.",
      body: <div className="space-y-4"><DropZone study={study} title={study.raw ? `${study.raw.source} added. Drop another to replace it` : "Drop the filled-in table"} /><Notes study={study} />{study.raw && <Problems study={study} />}</div>,
    },
    { id: "results", title: "Results", answer: "", blocked: null, body: <Results study={study} /> },
  ];
}

export function StepByStep({ study }: { study: Study }) {
  const [at, setAt] = useState(0);
  const { kind, raw } = study;

  // A new file moves on by itself. A reopened run table lands on its last question.
  useEffect(() => {
    if (raw && kind === "data") setAt(1);
    else if (raw && kind === "runs") setAt(4);
  }, [raw, kind]);

  if (kind === null) {
    return (
      <div className="mx-auto max-w-3xl space-y-6 py-14">
        <h1 className="text-3xl font-medium tracking-tight sm:text-4xl">Do you already have results?</h1>
        <div className="grid gap-4 sm:grid-cols-2">
          {([["data", "Yes, in a table", "You have a table with inputs and results. Find which inputs move the results."], ["runs", "Not yet", "Describe your inputs. Get a table of runs, fill in the results, and bring it back."]] as const).map(([k, title, text]) => (
            <button key={k} type="button" onClick={() => { study.setKind(k); setAt(0); }} className="cursor-pointer rounded-2xl border-2 border-border bg-card p-6 text-left transition-colors hover:border-primary">
              <span className="block text-xl font-medium">{title}</span>
              <span className="mt-2 block text-muted-foreground">{text}</span>
            </button>
          ))}
        </div>
        <p className="text-sm text-muted-foreground">Your table stays in this browser. Nothing is sent anywhere.</p>
      </div>
    );
  }

  const steps = kind === "data" ? dataSteps(study) : runSteps(study);
  const firstBlocked = steps.findIndex((s) => s.blocked !== null);
  const last = firstBlocked < 0 ? steps.length - 1 : firstBlocked;
  const index = Math.min(at, last);
  const step = steps[index];

  const next = () => {
    if (step.id === "method" && !study.createDesign()) return;

    if (step.id === "ranges") study.setConfirmed(true);
    setAt(index + 1);
  };

  return (
    <div className="mx-auto grid max-w-5xl gap-8 py-8 lg:grid-cols-[15rem_minmax(0,1fr)]">
      <nav aria-label="Questions" className="max-lg:hidden">
        <ol className="space-y-1">
          {steps.map((s, i) => (
            <li key={s.id}>
              <button type="button" disabled={i > last} aria-current={i === index ? "step" : undefined} onClick={() => setAt(i)} className={`w-full cursor-pointer rounded-lg px-3 py-2 text-left text-sm disabled:cursor-default disabled:opacity-40 ${i === index ? "bg-accent font-medium" : "hover:bg-muted"}`}>
                <span className="block">{["file", "columns", "rows", "ranges"].includes(s.id) ? { file: "Table", columns: "Columns", rows: "Problem rows", ranges: "Ranges" }[s.id] : { inputs: "Inputs", output: "Result", method: "Method", download: "Run table", return: "Bring it back", results: "Results" }[s.id]}</span>
                {i < index && s.answer && <span className="block truncate text-xs text-muted-foreground">{s.answer}</span>}
              </button>
            </li>
          ))}
        </ol>
      </nav>
      <section className="min-w-0 space-y-5">
        <p className="text-sm text-muted-foreground lg:hidden">Step {index + 1} of {steps.length}</p>
        <div className="space-y-2">
          <h1 className="text-2xl font-medium tracking-tight sm:text-3xl">{step.title}</h1>
          {step.help && <p className="max-w-prose text-muted-foreground">{step.help}</p>}
        </div>
        <ErrorNote study={study} />
        {step.body}
        <div className="flex flex-wrap items-center gap-3 border-t border-border pt-4">
          <Button type="button" size="lg" variant="ghost" onClick={() => (index === 0 ? study.reset() : setAt(index - 1))}>Back</Button>
          {index < steps.length - 1 && <Button type="button" size="lg" disabled={step.blocked !== null} onClick={next}>{step.id === "ranges" ? "These ranges are right" : "Continue"}</Button>}
          {step.blocked && <span className="text-sm text-muted-foreground">{step.blocked}</span>}
        </div>
      </section>
    </div>
  );
}
