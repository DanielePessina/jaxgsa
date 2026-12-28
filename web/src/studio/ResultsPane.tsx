/** The right side: the results of every method that fits, or the next step of a study. */

import { Radio } from "@base-ui/react/radio";
import { RadioGroup } from "@base-ui/react/radio-group";
import { lazy, Suspense, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, CircleAlert, Download, FolderOpen, LoaderCircle, SlidersHorizontal, TriangleAlert } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverHeader, PopoverTitle, PopoverTrigger } from "@/components/ui/popover";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { downloadBlob } from "@/site/download";
import type { EngineStartError } from "@/site/engineStart";
import type { AnalysisResult, ResultSlice, TimedResult } from "@/site/model";
import { load, save } from "@/site/session";
import type { PlotView } from "./DataPlot";
import { EffectGrid } from "./EffectGrid";
import { JOINT_ID, JointTable } from "./JointTable";
import type { EngineKey } from "./engines";
import { MethodHelpButton } from "./Help";
import { MethodBox } from "./MethodBox";
import { designName, factsOf, mainColumn, METHOD_FACTS, METHOD_GROUPS, NO_INTERVALS } from "./methodFacts";
import { Pick } from "./Pick";
import { pawnFloor } from "./plan";
import { CHART_ROWS, rankOrder } from "./ranking";
import { Estimate } from "./Numbers";
import { patternText } from "./RowSampling";
import { pText, shortText } from "./numberText";
import { durationText, listText, plural, timeText } from "./text";
import { TransportKey, transportParts } from "./TransportKey";
import { sliceOf, type MethodState } from "./useAnalyses";
import type { Study } from "./useStudy";

/** The chart library is half of the page, so the table shows before it arrives. */
const EffectChart = lazy(() => import("./EffectChart"));

const DataPlot = lazy(() => import("./DataPlot"));

const QUIET = "text-sm text-muted-foreground";

function Settings({ study }: { study: Study }) {
  const canRound = study.inputRanges.some((r) => r.range.dist === "uniform");

  return (
    <Popover>
      <PopoverTrigger render={<Button variant="ghost" size="sm" />}><SlidersHorizontal aria-hidden /> Settings</PopoverTrigger>
      <PopoverContent align="end" className="w-80 gap-4 p-4">
        <PopoverHeader><PopoverTitle>Settings</PopoverTitle></PopoverHeader>
        <FieldGroup className="gap-4">
          <Field data-invalid={study.orderError !== null}>
            <FieldLabel htmlFor="order">Polynomial order</FieldLabel>
            <Input id="order" inputMode="numeric" value={study.order} aria-invalid={study.orderError !== null} onChange={(e) => study.setOrder(e.target.value)} />
            {study.orderError ? (
              <FieldError className="text-destructive-text">{study.orderError}</FieldError>
            ) : (
              <FieldDescription>Used by PCE and Shapley. The fit lowers it when there are too few rows, and says so.</FieldDescription>
            )}
          </Field>
          <Field data-invalid={study.resamplesError !== null}>
            <FieldLabel htmlFor="resamples">Resamples for the intervals</FieldLabel>
            <Input id="resamples" inputMode="numeric" value={study.resamples} aria-invalid={study.resamplesError !== null} onChange={(e) => study.setResamples(e.target.value)} />
            {study.resamplesError ? (
              <FieldError className="text-destructive-text">{study.resamplesError}</FieldError>
            ) : (
              <FieldDescription>Each 95% interval comes from this many tables, drawn at random from your rows. More take longer.</FieldDescription>
            )}
          </Field>
          {canRound && (
            <Field>
              <FieldLabel>Input ranges</FieldLabel>
              <Button variant="outline" onClick={study.roundRanges}>Round the ranges outward</Button>
              <FieldDescription>Each range is in the header of its column. PCE, Shapley, HDMR, VKOGA and PAWN use them.</FieldDescription>
            </Field>
          )}
        </FieldGroup>
      </PopoverContent>
    </Popover>
  );
}

/** A short text about the settings of the run, with the order that was really fitted. */
function settingsText(result: AnalysisResult): string {
  const { order, order_requested: asked, ...rest } = result.settings;
  const parts = Object.entries(rest).map(([k, v]) => `${k}: ${String(v)}`);

  if (order !== undefined && order !== null) parts.unshift(`order: ${order}${asked !== undefined && asked !== order ? ` (you asked for ${asked})` : ""}`);

  return parts.join(", ");
}

function fitText({ fit }: ResultSlice): string {
  if (!fit) return "";

  if (!("explainedVariance" in fit)) {
    return Number.isFinite(fit.cvRmse) ? `For rows it has not seen, the error of the fit is ${shortText(fit.cvRmse / fit.stdY)} times the spread of the output (10 parts of the rows, each held out once).` : "";
  }

  // Rounded down, so 99.96% never reads as a perfect fit.
  const share = `${(Math.floor(1000 * fit.explainedVariance) / 10).toFixed(1)}% of the variation in this output.`;

  if (!("cvRmse" in fit)) {
    return Number.isFinite(fit.rmse) ? `The fitted curves and surfaces explain ${share} Their error is ${shortText(fit.rmse / fit.stdY)} times the spread of the output. Both numbers come from the rows of the fit. They say nothing about other rows.` : "";
  }

  const ratio = fit.cvRmse / fit.stdY;
  const explained = `The fitted polynomial explains ${share}`;

  return Number.isFinite(ratio) ? `${explained} For rows it has not seen, its error is ${shortText(ratio)} times the spread of the output (leave-one-out).` : explained;
}

/** Edge-to-edge cells, so that the numbers line up with the text around the table. */
const FLUSH = "**:data-[slot=table-cell]:first:pl-0 **:data-[slot=table-cell]:last:pr-0 **:data-[slot=table-head]:first:pl-0 **:data-[slot=table-head]:last:pr-0";

/** What the small numbers beside a value are. */
const UNDER = "block text-xs font-normal text-muted-foreground";

function ValueTable({ result, slice }: { result: AnalysisResult; slice: ResultSlice }) {
  const main = mainColumn(result.method, slice);

  const largest = Math.max(...slice.columns.filter((c) => c.key !== "p_values").flatMap((c) => [...c.values, ...(c.low ?? []), ...(c.high ?? [])]).filter(Number.isFinite).map(Math.abs));
  const digits = largest < 1 ? 4 : largest < 10 ? 3 : 2;

  return (
    <Table className={FLUSH} scrollLabel={`Values of ${factsOf(result.method)?.title ?? result.method}`}>
      <TableHeader>
        <TableRow>
          <TableHead>Input</TableHead>
          {slice.columns.map((c) => (
            <TableHead key={c.key} className={c.low ? "h-auto py-2 text-right" : "text-right"}>{c.label}{c.low && <span className={UNDER}>95% interval</span>}</TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rankOrder(main.values).map((i) => (
          <TableRow key={result.parameters[i]}>
            <TableCell className="max-w-48 truncate" title={result.parameters[i]}>{result.parameters[i]}</TableCell>
            {slice.columns.map((c) => (
              <TableCell key={c.key} className="text-right tabular-nums">
                {c.key === "p_values" ? <span className="font-semibold">{pText(c.values[i])}</span> : <Estimate value={c.values[i]} low={c.low?.[i] ?? NaN} high={c.high?.[i] ?? NaN} decimals={digits} />}
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

const Waiting = ({ children }: { children: ReactNode }) => (
  <p role="status" className={`flex items-center gap-2 py-8 ${QUIET}`}><LoaderCircle aria-hidden className="size-4 animate-spin" /> {children}</p>
);

/** The state of a method that has nothing to show for this output yet. */
function NoSlice({ state, output }: { state: MethodState; output: string }) {
  const skipped = state.skipped.get(output);

  if (skipped) return <p className={`py-8 ${QUIET}`}>{state.title} is left out: {skipped}.</p>;

  const failure = state.failures.get(output);

  if (failure !== undefined && state.status !== "computing") {
    return (
      <Alert className="border-destructive/40 bg-destructive/10">
        <CircleAlert aria-hidden />
        <AlertTitle>{state.status === "failed" ? failure : `${state.title} has no result for ${output}: ${failure}`}</AlertTitle>
        <AlertDescription><Button variant="outline" size="sm" className="mt-2" onClick={state.retry}>Try again</Button></AlertDescription>
      </Alert>
    );
  }

  if (state.status === "offered") {
    return (
      <Empty>
        <EmptyHeader>
          <EmptyTitle>{state.title} takes about {timeText(state.seconds)} on this table</EmptyTitle>
          <EmptyDescription>So it does not start by itself. The page stays usable while it runs, and you can stop it.</EmptyDescription>
        </EmptyHeader>
        <EmptyContent><Button onClick={state.start}>Compute {state.title}</Button></EmptyContent>
      </Empty>
    );
  }

  if (state.status === "stopped") {
    return (
      <Empty>
        <EmptyHeader><EmptyTitle>{state.title} is stopped</EmptyTitle></EmptyHeader>
        <EmptyContent><Button onClick={state.start}>Compute {state.title}</Button></EmptyContent>
      </Empty>
    );
  }

  return <Waiting>Computing {state.title}{state.late && ". It takes longer than expected."}</Waiting>;
}

/** One height for every state, so that the chart stays in its place. */
const INTERVAL_LINE = `flex min-h-8 flex-wrap items-center gap-2 ${QUIET}`;

/** The line above the chart about the intervals. They come after the result. */
function IntervalLine({ state, result }: { state: MethodState; result: TimedResult }) {
  const { intervals } = state;
  const stopButton = intervals.canStop && <Button variant="outline" size="sm" onClick={intervals.stop}>Stop</Button>;

  switch (intervals.status) {
    case "none":
      return null;
    case "computing":
      return (
        <p className={INTERVAL_LINE}>
          <LoaderCircle aria-hidden className="size-4 animate-spin" />
          Computing the 95% intervals{intervals.share !== null && `, ${Math.floor(100 * intervals.share)}%`}
          {intervals.late && ". It takes longer than expected."}
          {stopButton}
        </p>
      );
    case "stopped":
      return (
        <p className={INTERVAL_LINE}>
          The 95% intervals are stopped.
          <Button variant="outline" size="sm" onClick={intervals.start}>Compute the intervals</Button>
        </p>
      );
    case "offered":
      return (
        <p className={INTERVAL_LINE}>
          The 95% intervals take about {timeText(intervals.seconds)}.
          <Button variant="outline" size="sm" onClick={intervals.start}>Compute the intervals</Button>
        </p>
      );
    case "failed":
      return (
        <p className={INTERVAL_LINE}>
          {intervals.error}
          <Button variant="outline" size="sm" onClick={intervals.start}>Try again</Button>
        </p>
      );
    case "done":
      return result.intervals ? (
        <p className={INTERVAL_LINE}>
          The thin lines are 95% intervals ({plural(result.intervals.resamples, "resample")}, {durationText(result.intervals.milliseconds)}).
        </p>
      ) : null;
  }
}

/** Resamples that the intervals leave out, or that say little. */
function DrawNotes({ intervals }: { intervals: TimedResult["intervals"] }) {
  if (!intervals || intervals.droppedDraws + intervals.weakDraws === 0) return null;
  const { droppedDraws: dropped, weakDraws: weak, resamples, outputs } = intervals;

  return (
    <p className={QUIET}>
      {dropped > 0 && `${plural(dropped, "draw")} gave no number and ${dropped === 1 ? "is" : "are"} left out of the intervals. `}
      {weak > 0 && `${weak.toLocaleString("en")} of ${plural(resamples * outputs, "fit")} for the intervals had too little information in the drawn rows, so the intervals are less certain.`}
    </p>
  );
}

/** Methods that do not use the ranges of the inputs. */
const NO_RANGES: ReadonlySet<string> = new Set(["borgonovo", "optimal_transport", "rank", "hsic"]);

const sharedFit = ({ methods }: Study) => ["pce", "shapley"].every((key) => methods.some((m) => m.method === key));

function MethodResult({ study, state, output }: { study: Study; state: MethodState; output: string }) {
  const slice = sliceOf(state, output);
  const { result } = state;
  const facts = METHOD_FACTS[state.method];

  if (!result || !slice) return <NoSlice state={state} output={output} />;
  const usesRanges = !study.recipe && !facts.ownRuns && !NO_RANGES.has(state.method);
  const guessed = study.inputRanges.filter((r) => r.guessed).length;
  const { reference } = study;
  const joint = state.method === "optimal_transport" && study.joint.length > 0;

  return (
    <div className="flex flex-col gap-4">
      {(result.warnings ?? []).length > 0 && (
        <Alert className="border-output/60 bg-output/10">
          <TriangleAlert aria-hidden />
          <AlertTitle>Check this result</AlertTitle>
          <AlertDescription className="text-foreground/80">{(result.warnings ?? []).slice(0, 3).map((w) => <p key={w}>{w}</p>)}</AlertDescription>
        </Alert>
      )}
      <div className="flex flex-wrap items-center justify-between gap-x-4">
        <IntervalLine state={state} result={result} />
        {joint && <a href={`#${JOINT_ID}`} className="rounded-sm text-sm text-link underline underline-offset-4 outline-none focus-visible:ring-2 focus-visible:ring-ring">Several outputs together</a>}
      </div>
      <Suspense fallback={<Waiting>Drawing the chart</Waiting>}><EffectChart result={result} slice={slice} /></Suspense>
      {transportParts(slice.columns) && <TransportKey colour="var(--chart-1)" />}
      {result.parameters.length > CHART_ROWS && <p className={QUIET}>The chart shows the first {CHART_ROWS} inputs. The table lists all {result.parameters.length}.</p>}
      <DrawNotes intervals={result.intervals} />
      {slice.fit && <p className={QUIET}>{fitText(slice)}</p>}
      {usesRanges && guessed > 0 && (
        <p className={QUIET}>{guessed === study.inputRanges.length ? "The input ranges are" : `${plural(guessed, "input range")} ${guessed === 1 ? "is" : "are"}`} a guess from your table. If an input can go further, change its range in the header of its column.</p>
      )}
      <ValueTable result={result} slice={slice} />
      {joint && <JointTable study={study} slice={slice} />}
      <div className={`flex flex-col gap-2 ${QUIET}`}>
        {reference?.reference && slice.columns.some((c) => c.key === "ST") && (
          <p>
            Exact values for {reference.label}: S1 {reference.reference.S1.map((v) => v.toFixed(3)).join(", ")}; ST{" "}
            {reference.reference.ST.map((v) => v.toFixed(3)).join(", ")}. They follow the order {listText(result.parameters)}.
          </p>
        )}
        {state.failures.size > 0 && (
          <p>
            {plural(state.failures.size, "output")} {state.failures.size === 1 ? "has" : "have"} no result: {[...state.failures].slice(0, 3).map(([name, reason]) => `${name} (${reason})`).join("; ")}{state.failures.size > 3 && ` and ${state.failures.size - 3} more`}.{" "}
            <Button variant="outline" size="sm" onClick={state.retry}>Try again</Button>
          </p>
        )}
        {state.status === "stopped" && (
          <p>
            Stopped. {state.done} of {state.total} outputs are computed.{" "}
            <Button variant="outline" size="sm" onClick={state.start}>Compute all outputs</Button>
          </p>
        )}
        {state.status === "partly" && (
          <p>
            {state.done} of {state.total} outputs are computed. The others take about {timeText((state.total - state.done) * state.seconds)}, or start when you choose them.{" "}
            <Button variant="outline" size="sm" onClick={state.start}>Compute all outputs</Button>
          </p>
        )}
        {result.notes.map((n) => <p key={n}>{n}</p>)}
        <p>{study.engine} computed this in {durationText(result.milliseconds)}.{(state.method === "pce" || state.method === "shapley") && sharedFit(study) && " PCE and Shapley share one fit, so they show the same time."}</p>
        <details>
          <summary className="w-fit cursor-pointer rounded-sm font-medium text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring">About these numbers</summary>
          <div className="flex flex-col gap-2 pt-2">
            <p>{facts.measures}</p>
            <p>{facts.reading}</p>
            {"interval" in facts && <p>{facts.interval}</p>}
            {state.method === "pawn" && <p>With this number of rows, an input without any effect still gets about {pawnFloor(study.independentRows).toFixed(2)}.</p>}
            <p>
              Settings: {settingsText(result)}.{" "}
              <a href={facts.docs} target="_blank" rel="noreferrer" className="text-link underline underline-offset-4">How {facts.title} works</a>
            </p>
          </div>
        </details>
      </div>
    </div>
  );
}

/** Which rows the numbers come from. */
function rowsText({ recipe, design, rows, complete, methods, rowsUsed, independentRows, rowsLeftOut }: Study): string {
  const word = recipe ? "run" : "row";
  const left = rowsLeftOut > 0 ? ` ${plural(rowsLeftOut, word)} left out. The Excel file lists them.` : "";

  // Under the plot stands how many rows there are.
  if (!design || design.method === "random") return left.trim();
  const others = methods.some((m) => !METHOD_FACTS[m.method].ownRuns);
  const extra = rows.reading?.method === "sobol" ? rows.reading.extraRows : 0;
  const used = extra > 0 ? `${(rowsUsed - extra).toLocaleString("en")} of ${plural(rowsUsed, word)}. The rest are for second-order indices` : `all ${plural(rowsUsed, word)}`;
  const own = complete ? `${METHOD_FACTS[design.method].title} uses ${used}.` : "";

  return `${own}${others ? ` The other methods use the ${independentRows.toLocaleString("en")} independent ${word}s, because the rest repeat their values.` : ""}${left}`.trim();
}

/** One output, or one time of an output. */
function OutputPick({ study }: { study: Study }) {
  const { outputs, output } = study;

  if (!output) return null;
  const names = [...new Set(outputs.map((o) => o.output))];
  const times = outputs.filter((o) => o.output === output.output);

  return (
    <div data-tour="output" className="flex min-w-0 items-center gap-2">
      <h2 className="shrink-0 text-base font-medium">Effects on</h2>
      {names.length > 1 ? (
        <Pick label="Output" className="min-w-0" value={output.output} options={names.map((n) => [n, n])} onChange={(n) => study.showOutput(outputs.find((o) => o.output === n)?.label ?? null)} />
      ) : (
        <span className="truncate text-base font-medium">{output.output}</span>
      )}
      {times.length > 1 && (
        <>
          <span className="shrink-0 text-base">at time</span>
          <Pick label="Time" value={output.label} options={times.map((t) => [t.label, String(t.time)])} onChange={study.showOutput} />
        </>
      )}
    </div>
  );
}

function Progress({ study }: { study: Study }) {
  const busy = study.methods.filter((m) => m.status === "computing");
  const [first] = busy;
  const ready = study.methods.filter((m) => m.status === "done").length;

  // A screen reader hears one line when everything is there, not one per output.
  if (!first) return ready > 0 ? <span role="status" className="sr-only">Results are ready for {plural(ready, "method")}.</span> : null;

  return (
    <span className={`flex items-center gap-2 ${QUIET}`}>
      <LoaderCircle aria-hidden className="size-4 animate-spin" />
      {listText(busy.map((m) => m.title))}
      {first.total > 1 && `, ${first.done} of ${first.total} outputs`}
      {busy.some((m) => m.late) && ". It takes longer than expected."}
    </span>
  );
}

/** How to read the grid, in the words that the methods on screen need. */
function GridKey({ study }: { study: Study }) {
  const has = (key: string) => study.methods.some((m) => m.method === key);
  const borgonovo = study.methods.find((m) => m.method === "borgonovo");
  const delta = borgonovo && sliceOf(borgonovo, study.output?.label)?.columns.find((c) => c.key === METHOD_FACTS.borgonovo.main);
  const above = delta?.low?.some((low, i) => low > delta.values[i]);

  return (
    <p>
      {study.methods.length > 1 && "Each column has its own scale. "}
      {(has("borgonovo") || has("pawn")) && "delta and PAWN stay a little above 0 for an input without any effect. "}
      {has("optimal_transport") && "So does ot: the dotted line, the noise floor, shows how far. The solid part of its bar is the shift of the mean, and the hatched part the change of the spread or the shape. The interval is that of the whole bar. "}
      {above && `Borgonovo: ${METHOD_FACTS.borgonovo.interval.replace(/^R/, "r")}`}
    </p>
  );
}

/** What the user can want to know about the results, behind one line. The line itself counts the rows that are left out. */
function AboutResults({ study, grid }: { study: Study; grid: boolean }) {
  const { rowsLeftOut, recipe, methods } = study;
  const rows = rowsText(study);

  if (!rows && !(grid && methods.length > 0)) return null;

  return (
    <details data-tour="about" className={QUIET}>
      <summary className="w-fit cursor-pointer rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-ring">About these results{rowsLeftOut > 0 && `: ${plural(rowsLeftOut, recipe ? "run" : "row")} left out`}</summary>
      <div className="flex flex-col gap-3 pt-3">
        {grid && methods.length > 0 && <GridKey study={study} />}
        {rows && <p>{rows}</p>}
      </div>
    </details>
  );
}

/** One short message when the chosen engine could not start, with the reason kept below. */
function EngineStart({ failure, onEngine, onRetry }: { failure: EngineStartError; onEngine: (engine: EngineKey) => void; onRetry: () => void }) {
  const noWebAssembly = !failure.webAssembly;

  const useJax = () => {
    onEngine("jax");
    requestAnimationFrame(() => {
      document.querySelector<HTMLElement>('[aria-label="Engine"] [role="radio"]')?.focus();
    });
  };

  return (
    <Alert className="border-destructive/40 bg-destructive/10">
      <CircleAlert aria-hidden />
      <AlertTitle>{noWebAssembly ? "This browser cannot run WebAssembly, so neither engine can compute." : failure.message}</AlertTitle>
      <AlertDescription className="text-foreground/80">
        <div className="flex flex-col items-start gap-2">
          {!noWebAssembly && (
            <span className="flex gap-2">
              {failure.engine !== "jax" && <Button variant="outline" size="sm" onClick={useJax}>Use JAX</Button>}
              <Button variant="outline" size="sm" onClick={onRetry}>Try again</Button>
            </span>
          )}
          <p className="text-xs break-words">{failure.reason}</p>
        </div>
      </AlertDescription>
    </Alert>
  );
}

const VIEWS = { median: "Median", spread: "Shift and spread" } as const satisfies Record<PlotView, string>;

/** What the plot shows over the dots. */
function ViewSwitch({ view, onChange }: { view: PlotView; onChange: (view: PlotView) => void }) {
  return (
    <RadioGroup value={view} onValueChange={(next: PlotView) => onChange(next)} aria-label="Plot" className="ml-auto flex h-7 shrink-0 rounded-md bg-muted p-0.5">
      {Object.entries(VIEWS).map(([key, title]) => (
        <Radio.Root
          key={key} value={key}
          className="flex cursor-pointer items-center rounded-sm px-2 text-xs font-medium text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-foreground data-checked:bg-background data-checked:text-foreground data-checked:shadow-sm"
        >
          {title}
        </Radio.Root>
      ))}
    </RadioGroup>
  );
}

/** In place of the grid when it has no column. */
function NoMethods({ study, onEdit, onReasons }: { study: Study; onEdit: () => void; onReasons: () => void }) {
  const available = METHOD_GROUPS.some(([, keys]) => keys.some((m) => !study.left.has(m)));

  if (study.rows.elsewhere) {
    const { sampling, pattern, refusal } = study.rows;
    /** The design that the user names, and that the rows are not. */
    const named = sampling === "sobol" || sampling === "efast" ? designName(sampling) : null;

    return (
      <NoGrid title={named ? `These rows are not a complete ${named}` : pattern ? "These rows look like a design for one method" : "These rows are a design for one method"} actions={<><Button variant="outline" size="sm" onClick={onEdit}>Generate a design here</Button><Button variant="outline" size="sm" onClick={() => study.setSampling("random")}>Take the rows as a random sample</Button></>}>
        {named ? refusal : `${patternText(study)} Such rows are not a random sample, and the studio does not know their order, so no method can use them. ${refusal ? `They are not a complete Sobol design: ${refusal}` : ""}`}
      </NoGrid>
    );
  }

  return available
    ? <NoGrid title="No method is on" actions={null}>Turn one on under Methods.</NoGrid>
    : <NoGrid title="No method can use this table" actions={<Button variant="outline" size="sm" onClick={onReasons}>Show the reasons</Button>}>Each method needs something that this table does not have.</NoGrid>;
}

const NoGrid = ({ title, children, actions }: { title: string; children: ReactNode; actions: ReactNode }) => (
  <div className="flex flex-col items-start gap-2 rounded-lg border bg-card p-4 text-sm">
    <h3 className="font-medium">{title}</h3>
    <p className="text-muted-foreground">{children}</p>
    {actions && <div className="flex flex-wrap gap-2 pt-1">{actions}</div>}
  </div>
);

function Results({ study, onEdit, onEngine }: { study: Study; onEdit: () => void; onEngine: (engine: EngineKey) => void }) {
  const { methods, output, problem, input, points, startError } = study;
  /** The method whose page is open. Null for the grid. */
  const [detail, setDetail] = useState<string | null>(null);
  const [view, setView] = useState<PlotView>("median");
  const [failed, setFailed] = useState(false);
  const [choosing, setChoosing] = useState(() => load("methods-open") === "yes");
  const picture = useRef<HTMLDivElement>(null);

  if (!output || !problem) return null;
  const open = methods.find((m) => m.method === detail);
  // The two parts of optimal transport are what this view of the plot shows.
  const transport = methods.some((m) => m.method === "optimal_transport");
  const busy = methods.some((m) => m.status === "computing");
  const results = methods.every((m) => m.status === "done" && m.failures.size === 0) ? "All results" : "Computed results";
  const hasResults = methods.some((m) => m.result !== null);
  // The files hold every output, not only the one on screen.
  const waiting = methods.some((m) => !NO_INTERVALS.has(m.method) && m.result !== null && (m.result.intervals?.outputs ?? 0) < m.result.slices.length);

  const openMethods = (next: boolean) => {
    setChoosing(next);
    save("methods-open", next ? "yes" : "no");
  };

  const saveImage = async () => {
    setFailed(false);

    try {
      if (!picture.current) return;
      const { toBlob } = await import("html-to-image");
      // The grid shows all its rows and methods in the picture, also those that need scrolling on the page.
      picture.current.dataset.whole = "";
      const blob = await toBlob(picture.current, { pixelRatio: 3, backgroundColor: getComputedStyle(document.body).backgroundColor });

      if (!blob) throw new Error("no image");
      downloadBlob(`${open?.method ?? "all-methods"}-${output.label}`.replace(/[^\p{L}\p{N}_-]+/gu, "-") + ".png", blob);
    } catch {
      setFailed(true);
    } finally {
      if (picture.current) delete picture.current.dataset.whole;
    }
  };

  return (
    <>
      <PaneHead title={<OutputPick study={study} />}>
        <Settings study={study} />
        <DropdownMenu>
          <DropdownMenuTrigger data-tour="export" render={<Button variant="outline" size="sm" disabled={busy || !hasResults} />}><Download aria-hidden /> Export</DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-56">
            <DropdownMenuItem onClick={() => study.downloadResults("xlsx")}>{results}, Excel (.xlsx)</DropdownMenuItem>
            <DropdownMenuItem onClick={() => study.downloadResults("csv")}>{results}, CSV (.csv)</DropdownMenuItem>
            <DropdownMenuItem onClick={() => void saveImage()}>This view, image (.png)</DropdownMenuItem>
            {waiting && <p className="px-2 py-1.5 text-xs text-muted-foreground">Some intervals are not ready. They stay empty in the files.</p>}
          </DropdownMenuContent>
        </DropdownMenu>
      </PaneHead>
      <div className="relative flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4" tabIndex={0} role="region" aria-label="Results of the methods">
        {failed && <p role="alert" className="text-sm text-destructive-text">The image could not be made. Export the results as Excel or CSV.</p>}
        {startError && <EngineStart failure={startError} onEngine={onEngine} onRetry={study.retryStart} />}
        {(!startError || hasResults) && (
          <>
            {!open && <MethodBox study={study} open={choosing} onOpen={openMethods} />}
            <div ref={picture} className="flex shrink-0 grow flex-col gap-3 data-whole:min-w-min">
              {open ? (
                <Tabs value={open.method} onValueChange={(v) => setDetail(String(v))} className="gap-4">
                  <div className="flex items-center gap-3 *:shrink-0">
                    <Button variant="outline" size="sm" onClick={() => setDetail(null)}><ArrowLeft aria-hidden /> All methods</Button>
                    {methods.length > 1 && <TabsList className="h-auto! shrink! flex-wrap justify-start">{methods.map((m) => <TabsTrigger key={m.method} value={m.method} className="h-6.5 flex-none">{m.title}</TabsTrigger>)}</TabsList>}
                    <MethodHelpButton method={open.method} />
                  </div>
                  {methods.map((m) => <TabsContent key={m.method} value={m.method}><MethodResult study={study} state={m} output={output.label} /></TabsContent>)}
                </Tabs>
              ) : (
                <>
                  {methods.length === 0 ? <NoMethods study={study} onEdit={onEdit} onReasons={() => openMethods(true)} /> : <EffectGrid methods={methods} output={output.label} inputs={problem.names} selected={input} order={study.rowOrder} onSort={study.sortBy} colourOf={study.colourOf} onSelect={study.pickInput} onOpen={setDetail} />}
                  {transport && <TransportKey colour="var(--foreground)"><span>Optimal transport:</span></TransportKey>}
                  {input !== null && points && (
                    <div data-tour="plot" className="flex flex-1 flex-col gap-3">
                      <h3 className="flex min-w-0 items-center gap-2 pt-1 text-sm font-medium">
                        <span aria-hidden className="size-2.5 shrink-0 rounded-xs" style={{ background: study.colourOf(input) }} />
                        <span className="truncate">{output.label} against {input}</span>
                        {transport && <ViewSwitch view={view} onChange={setView} />}
                      </h3>
                      <Suspense fallback={<div className="min-h-64 flex-1"><Waiting>Drawing the plot</Waiting></div>}><DataPlot {...points} input={input} output={output.label} colour={study.colourOf(input)} unit={study.recipe ? "run" : "row"} total={study.rowsUsed} view={transport ? view : "median"} /></Suspense>
                    </div>
                  )}
                </>
              )}
            </div>
            <div className="flex min-h-7 flex-wrap items-center justify-between gap-2">
              <Progress study={study} />
              {methods.filter((m) => m.status === "computing").length > 0 && methods.map((m) => m.canStop && (
                <Button key={m.method} variant="outline" size="sm" onClick={m.stop}>Stop {m.title}</Button>
              ))}
            </div>
            <AboutResults study={study} grid={!open} />
          </>
        )}
      </div>
    </>
  );
}

function PaneHead({ title = <h2 className="font-medium">Results</h2>, children }: { title?: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex h-12 shrink-0 items-center gap-2 border-b bg-card px-4 text-sm">
      {title}
      <span className="ml-auto flex items-center gap-2">{children}</span>
    </div>
  );
}

const Step = ({ n, title, children }: { n: number; title: string; children: ReactNode }) => (
  <li className="flex gap-3">
    <span aria-hidden className="flex size-6 shrink-0 items-center justify-center rounded-full bg-primary text-xs font-medium text-primary-foreground">{n}</span>
    <div className="flex flex-1 flex-col items-start gap-3">
      <h3 className="leading-6 font-medium">{title}</h3>
      {children}
    </div>
  </li>
);

/** A study without results: take the table away, and bring it back. */
function NextSteps({ study, onOpen, onEdit }: { study: Study; onOpen: () => void; onEdit: () => void }) {
  return (
    <ol data-tour="next" className="flex flex-col gap-6 overflow-y-auto p-4 text-sm">
      <Step n={1} title="Download the sampling design">
        <p className="text-muted-foreground">The Excel file remembers the study, so you can bring it back in any browser.</p>
        <span className="flex gap-2">
          <Button onClick={() => study.downloadRuns("xlsx")}><Download aria-hidden /> Excel</Button>
          <Button variant="outline" onClick={() => study.downloadRuns("csv")}><Download aria-hidden /> CSV</Button>
        </span>
      </Step>
      <Step n={2} title="Run your model once per row">
        <p className="text-muted-foreground">Write each result in the same row. Keep the run_id column. You can sort the rows and add columns.</p>
        {study.fillableBy && <Button variant="outline" onClick={study.fillExample}>Fill in the {study.fillableBy.label} example</Button>}
      </Step>
      <Step n={3} title="Bring the table back">
        <p className="text-muted-foreground">Open it here, or drop it anywhere on this page. The results then appear by themselves.</p>
        <Button variant="outline" onClick={onOpen}><FolderOpen aria-hidden /> Open the filled-in table</Button>
      </Step>
      <li><Button variant="link" className="h-auto p-0 text-link" onClick={onEdit}>Change the study</Button></li>
    </ol>
  );
}

/** A new `visit` shows the grid again. */
export function ResultsPane({ study, visit, onOpen, onEdit, onEngine }: { study: Study; visit: number; onOpen: () => void; onEdit: () => void; onEngine: (engine: EngineKey) => void }) {
  return (
    <section aria-label="Results" className="flex h-full flex-col">
      {study.ready ? (
        <Results key={`${study.view.opened} ${visit}`} study={study} onEdit={onEdit} onEngine={onEngine} />
      ) : (
        <>
          <PaneHead title={<h2 className="font-medium">{study.recipe && !study.raw ? "Next steps" : "Results"}</h2>} />
          {study.recipe && !study.raw ? (
            study.making ? <div className="px-4"><Waiting>Generating the sampling design</Waiting></div> : study.design && <NextSteps study={study} onOpen={onOpen} onEdit={onEdit} />
          ) : (
            <Empty data-tour="waiting">
              <EmptyHeader>
                <EmptyTitle>{study.making ? "Generating the sampling design again" : "No results yet"}</EmptyTitle>
                <EmptyDescription>{study.making ? "It takes a moment." : "The line above the table says what is needed first."}</EmptyDescription>
              </EmptyHeader>
            </Empty>
          )}
        </>
      )}
    </section>
  );
}
