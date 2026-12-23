/** Describe the inputs and choose a design, to get a run table. */

import { useId, type ClipboardEvent } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { DesignForm } from "@/site/designForm";
import { efastDefaultPoints } from "@/site/designForm";
import type { DesignMethod } from "@/site/model";
import { blankRow } from "@/site/problemRows";
import { EXAMPLES } from "./examples";
import { METHOD_FACTS } from "./methodFacts";
import { rowsFromPaste } from "./pasteInputs";
import { ErrorNote } from "./Problems";
import { DistSelect, RangeFields } from "./RangeFields";
import { FIELD, plural } from "./ui";
import { readRange, type Study } from "./useStudy";

function Inputs({ study }: { study: Study }) {
  const { inputs, setInputs } = study;

  const onPaste = (at: number) => (e: ClipboardEvent) => {
    const rows = rowsFromPaste(e.clipboardData.getData("text/plain"));

    if (rows.length === 0) return;
    e.preventDefault();
    setInputs([...inputs.slice(0, at), ...rows, ...inputs.slice(at + 1)]);
  };

  return (
    <fieldset className="space-y-3">
      <legend className="text-lg font-medium">Inputs</legend>
      <p className="text-sm text-muted-foreground">
        Give each input the range you want to study. You can paste three columns from Excel (name, lowest, highest) into a name field.
      </p>
      <ul className="space-y-3">
        {inputs.map((row, i) => {
          const { name, ...range } = row;
          const label = name.trim() || `input ${i + 1}`;
          const untouched = name === "" && range.dist === "uniform";

          return (
            // The list only grows at the end, so the position is a stable key.
            <li key={i} className="grid grid-cols-[minmax(8rem,1fr)_minmax(8rem,11rem)_minmax(9rem,12rem)_2rem] items-start gap-2 max-sm:grid-cols-[1fr_2rem] max-sm:[&>*:nth-child(2)]:col-start-1 max-sm:[&>*:nth-child(3)]:col-start-1">
              <input
                aria-label={`Name of input ${i + 1}`}
                placeholder="Temperature (°C)"
                className={`${FIELD} w-full`}
                value={name}
                onPaste={onPaste(i)}
                onChange={(e) => setInputs(inputs.map((r, k) => (k === i ? { ...r, name: e.target.value } : r)))}
              />
              <DistSelect name={label} range={range} onChange={(next) => setInputs(inputs.map((r, k) => (k === i ? { ...next, name } : r)))} />
              <RangeFields
                name={label}
                range={range}
                error={untouched ? null : readRange(range).error}
                onChange={(next) => setInputs(inputs.map((r, k) => (k === i ? { ...next, name } : r)))}
              />
              <Button
                type="button"
                size="icon"
                variant="ghost"
                aria-label={`Remove ${label}`}
                disabled={inputs.length === 1}
                className="max-sm:col-start-2 max-sm:row-start-1"
                onClick={() => setInputs(inputs.filter((_, k) => k !== i))}
              >
                <X aria-hidden />
              </Button>
            </li>
          );
        })}
      </ul>
      <Button type="button" variant="outline" onClick={() => setInputs([...inputs, blankRow()])}>Add an input</Button>
    </fieldset>
  );
}

function Outputs({ study }: { study: Study }) {
  const { outputs, setOutputs } = study;

  return (
    <fieldset className="space-y-3">
      <legend className="text-lg font-medium">Results your model gives</legend>
      <p className="text-sm text-muted-foreground">
        Each one becomes an empty column in the run table. For a result over time, end the name with _t and the time, for example level_t10.
      </p>
      <ul className="space-y-2">
        {outputs.map((name, i) => (
          <li key={i} className="flex gap-2">
            <input
              aria-label={`Name of result ${i + 1}`}
              placeholder="Yield (%)"
              className={`${FIELD} w-full max-w-sm`}
              value={name}
              onChange={(e) => setOutputs(outputs.map((o, k) => (k === i ? e.target.value : o)))}
            />
            {outputs.length > 1 && (
              <Button type="button" size="icon" variant="ghost" aria-label={`Remove result ${name || i + 1}`} onClick={() => setOutputs(outputs.filter((_, k) => k !== i))}>
                <X aria-hidden />
              </Button>
            )}
          </li>
        ))}
      </ul>
      <Button type="button" variant="outline" onClick={() => setOutputs([...outputs, ""])}>Add a result</Button>
    </fieldset>
  );
}

const SIZE_FIELD = { sobol: "baseN", morris: "nTrajectories", kucherenko: "nSamples", efast: "nPerCurve" } as const satisfies Record<DesignMethod, keyof DesignForm>;

const SIZE_LABEL = {
  sobol: "Base samples (a power of 2)",
  morris: "Paths through the input space",
  kucherenko: "Runs to aim for",
  efast: "Points per input",
} satisfies Record<DesignMethod, string>;

function Settings({ study, method }: { study: Study; method: DesignMethod }) {
  const id = useId();
  const { form, sizeErrors } = study;

  const field = (key: keyof DesignForm, label: string, placeholder?: string) => (
    <div className="space-y-1">
      <label htmlFor={`${id}-${key}`} className="block text-sm">{label}</label>
      <input
        id={`${id}-${key}`}
        inputMode="numeric"
        className={`${FIELD} w-40 tabular-nums`}
        placeholder={placeholder}
        value={form[key]}
        aria-invalid={sizeErrors[key] !== undefined}
        aria-describedby={sizeErrors[key] ? `${id}-${key}-error` : undefined}
        onChange={(e) => study.setForm({ [key]: e.target.value })}
      />
      {sizeErrors[key] && <p id={`${id}-${key}-error`} className="text-xs text-destructive">{sizeErrors[key]}</p>}
    </div>
  );

  return (
    <div className="space-y-3">
      <p className="text-sm text-muted-foreground">More runs give steadier results.</p>
      <div className="flex flex-wrap items-start gap-4">
        {field(SIZE_FIELD[method], SIZE_LABEL[method], method === "efast" ? String(efastDefaultPoints(study.inputs.length)) : undefined)}
        {method === "morris" && field("nLevels", "Levels per input")}
        {field("seed", "Random seed")}
      </div>
    </div>
  );
}

function Designs({ study }: { study: Study }) {
  return (
    <fieldset className="space-y-3">
      <legend className="text-lg font-medium">Method</legend>
      <p className="text-sm text-muted-foreground">Each method needs its own set of runs.</p>
      <div className="grid gap-2 sm:grid-cols-2">
        {study.designMethods.map((m) => {
          const runs = study.runsFor(m);
          const on = study.method === m;

          return (
            <label
              key={m}
              className={`cursor-pointer rounded-lg border p-3 has-focus-visible:ring-2 has-focus-visible:ring-ring ${on ? "border-primary bg-primary/10" : "border-border bg-card hover:bg-muted"}`}
            >
              <span className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 font-medium">
                  <input type="radio" name="design-method" className="size-4 accent-primary" checked={on} onChange={() => study.setMethod(m)} />
                  {METHOD_FACTS[m].title}
                </span>
                {/* Duplicate points are dropped, so this is an upper bound. */}
                <span className="text-sm tabular-nums text-primary">{runs === null ? "" : `up to ${plural(runs, "run")}`}</span>
              </span>
              <span className="mt-1.5 block text-sm text-muted-foreground">{METHOD_FACTS[m].measures}</span>
            </label>
          );
        })}
      </div>
      {study.method && <Settings study={study} method={study.method} />}
    </fieldset>
  );
}

export function StudyForm({ study }: { study: Study }) {
  const waits =
    study.formProblem ?? (study.method === null ? "Choose a method." : (Object.values(study.sizeErrors)[0] ?? null));

  return (
    <div className="mx-auto max-w-6xl space-y-6 py-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 tabIndex={-1} className="text-2xl font-medium tracking-tight outline-none">Make a table of runs for your model</h1>
        <label className="flex items-center gap-2 text-sm">
          Start from an example
          <select className={`${FIELD} cursor-pointer`} value="" onChange={(e) => study.loadExample(e.target.value)}>
            <option value="" disabled>Choose one</option>
            {EXAMPLES.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
          </select>
        </label>
      </div>
      <form
        className="space-y-6"
        onSubmit={(e) => {
          e.preventDefault();
          study.createDesign();
        }}
      >
        <div className="grid gap-10 lg:grid-cols-2">
          <div className="space-y-8">
            <Inputs study={study} />
            <Outputs study={study} />
          </div>
          <Designs study={study} />
        </div>
        <ErrorNote study={study} />
        <div className="flex flex-wrap items-center gap-3 border-t border-border pt-5">
          <Button type="submit" size="lg" disabled={waits !== null || study.making}>
            {study.making ? "Making the run table…" : "Make the run table"}
          </Button>
          {study.making && <Button type="button" size="lg" variant="outline" onClick={study.clearTable}>Stop</Button>}
          <p className="text-sm text-muted-foreground">{waits}</p>
        </div>
      </form>
    </div>
  );
}
