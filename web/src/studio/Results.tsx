/** The answer: inputs ranked by one method, for one output at one time. */

import { useState } from "react";
import { Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { AnalysisResult, ResultSlice } from "@/site/model";
import { yColumnLabel } from "@/site/model";
import { formatIndex } from "@/site/format";
import { factsOf } from "./methodFacts";
import { RankChart, rankOrder } from "./RankChart";
import { Box, FIELD, listText, plural } from "./ui";
import type { Study } from "./useStudy";

function Values({ slice, parameters, main }: { slice: ResultSlice; parameters: string[]; main: string }) {
  const lead = slice.columns.find((c) => c.key === main) ?? slice.columns[0];

  return (
    <details className="text-sm">
      <summary className="cursor-pointer font-medium text-primary">All values</summary>
      <div role="region" aria-label="All values" tabIndex={0} className="mt-2 max-h-80 overflow-auto outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <table className="w-full tabular-nums">
          <thead className="sticky top-0 bg-card">
            <tr className="text-muted-foreground">
              <th scope="col" className="py-1 text-left font-normal">Input</th>
              {slice.columns.map((c) => <th key={c.key} scope="col" className="py-1 pl-3 text-right font-normal">{c.label}</th>)}
            </tr>
          </thead>
          <tbody>
            {rankOrder(lead.values).map((i) => (
              <tr key={parameters[i]} className="border-t border-border/60">
                <th scope="row" className="py-1 pr-2 text-left font-normal break-words">{parameters[i]}</th>
                {slice.columns.map((c) => <td key={c.key} className="py-1 pl-3 text-right">{formatIndex(c.values[i])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

/** Settings of the run in one line, with the order that was really fitted. */
export function settingsText(result: AnalysisResult): string {
  const { order, order_requested: asked, ...rest } = result.settings;

  const parts = Object.entries(rest).map(([k, v]) => `${k}: ${String(v)}`);

  if (order !== undefined && order !== null) {
    parts.unshift(`order: ${order}${asked !== undefined && asked !== order ? ` (you asked for ${asked})` : ""}`);
  }

  return parts.join(", ");
}

/** Floor, so 99.96% never reads as a perfect fit. */
const percent = (v: number) => `${(Math.floor(1000 * v) / 10).toFixed(1)}%`;

function Fit({ slice }: { slice: ResultSlice }) {
  if (!slice.fit) return null;
  const { explainedVariance, cvRmse, stdY } = slice.fit;
  const ratio = cvRmse / stdY;

  return (
    <p>
      The fitted polynomial explains {percent(explainedVariance)} of the variation in this output.
      {Number.isFinite(ratio) && ` For rows it has not seen, its error is ${formatIndex(ratio)} times the spread of the output (leave-one-out).`}
    </p>
  );
}

function ResultView({ study, result }: { study: Study; result: AnalysisResult }) {
  const outputs = [...new Set(result.slices.map((s) => s.output))];
  const [output, setOutput] = useState(outputs[0]);
  const [time, setTime] = useState<number | null>(null);
  const ofOutput = result.slices.filter((s) => s.output === output);
  const shown = ofOutput.length > 0 ? ofOutput : result.slices;
  const slice = shown.find((s) => s.time === time) ?? shown[0];
  const facts = factsOf(result.method);
  const main = facts?.main ?? slice.columns[0].key;
  const hasShares = slice.columns.some((c) => c.key === "ST");
  const label = yColumnLabel(slice.output, slice.time);
  const settings = settingsText(result);

  return (
    <div className="space-y-4">
      {outputs.length > 1 || shown.length > 1 ? (
        <div className="flex flex-wrap items-center gap-3">
          {outputs.length > 1 && (
            <label className="flex min-w-0 items-center gap-2">
              Output
              <select aria-label="Output" className={`${FIELD} max-w-48 cursor-pointer`} value={slice.output} onChange={(e) => setOutput(e.target.value)}>
                {outputs.map((o) => <option key={o}>{o}</option>)}
              </select>
            </label>
          )}
          {shown.length > 1 && (
            <label className="flex items-center gap-2">
              Time
              <select aria-label="Time" className={`${FIELD} cursor-pointer`} value={slice.time} onChange={(e) => setTime(Number(e.target.value))}>
                {shown.map((s) => <option key={s.time} value={s.time}>{s.time}</option>)}
              </select>
            </label>
          )}
        </div>
      ) : null}
      {(result.warnings ?? []).length > 0 && (
        <Box tone="stop" role="alert">
          <p className="font-medium">Check this result</p>
          {(result.warnings ?? []).map((w) => <p key={w}>{w}</p>)}
        </Box>
      )}
      <h3 className="font-medium">What moves {label}</h3>
      <RankChart
        slice={slice}
        parameters={result.parameters}
        main={main}
        title={`${facts?.title ?? result.method} indices for ${label}`}
        fileName={`${result.method}-${label}`.replace(/[^\p{L}\p{N}_-]+/gu, "-")}
      />
      <Values slice={slice} parameters={result.parameters} main={main} />
      <div className="space-y-2 text-muted-foreground">
        <p>{facts?.reading}</p>
        <Fit slice={slice} />
        {study.reference && hasShares && (
          <p>
            Exact values for {study.example?.label}: S1 {study.reference.S1.map((v) => v.toFixed(3)).join(", ")}; ST{" "}
            {study.reference.ST.map((v) => v.toFixed(3)).join(", ")}. They follow the order {listText(result.parameters)}.
          </p>
        )}
        {result.notes.map((n) => <p key={n}>{n}</p>)}
        {settings && <p>Settings: {settings}.</p>}
        {facts && (
          <p>
            <a href={facts.docs} target="_blank" rel="noreferrer" className="text-primary underline underline-offset-4">
              How {facts.title} works
            </a>
          </p>
        )}
      </div>
    </div>
  );
}

export function Results({ study }: { study: Study }) {
  const { results, progress } = study;
  const [method, setMethod] = useState("");
  const result = results.find((r) => r.method === method) ?? results[0];

  if (!result && !progress) return null;

  return (
    <section aria-label="Results" className="space-y-4 rounded-xl border border-border bg-card p-4 text-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="results-heading" tabIndex={-1} className="text-lg font-medium outline-none">Results</h2>
        {results.length > 0 && !progress && (
          <span className="flex flex-wrap gap-2">
            <Button type="button" onClick={() => study.downloadResults("xlsx")}><Download aria-hidden /> Excel</Button>
            <Button type="button" variant="outline" onClick={() => study.downloadResults("csv")}><Download aria-hidden /> CSV</Button>
          </span>
        )}
      </div>
      {progress && (
        <div className="space-y-2">
          <div className="flex items-center justify-between gap-3">
            <span>
              Computing {factsOf(progress.method)?.title}, method {progress.step + 1} of {progress.steps}
              {progress.slices > 1 && `, output ${Math.min(progress.slice + 1, progress.slices)} of ${progress.slices}`}
            </span>
            <Button type="button" size="sm" variant="outline" onClick={study.cancel}>Stop</Button>
          </div>
          <progress
            aria-label="Progress"
            className="h-2 w-full accent-primary"
            max={progress.steps * progress.slices}
            // One method on one output has no steps to count, so the bar only shows that it works.
            value={progress.steps * progress.slices === 1 ? undefined : progress.step * progress.slices + progress.slice}
          />
        </div>
      )}
      {result && (
        <>
          <p className="text-muted-foreground">
            From {plural(study.rowsUsed, "row")}.
            {study.rowsLeftOut > 0 && ` ${plural(study.rowsLeftOut, "row")} left out. The Excel file lists them.`}
            {!progress && results.length < study.methods.length && " The other methods did not finish."}
          </p>
          {results.length > 1 && (
            <div role="group" aria-label="Method" className="flex flex-wrap gap-1.5">
              {results.map((r) => (
                <button
                  key={r.method}
                  type="button"
                  aria-pressed={r === result}
                  onClick={() => setMethod(r.method)}
                  className={`cursor-pointer rounded-full border px-3 py-1 ${r === result ? "border-primary bg-primary text-primary-foreground" : "border-border hover:bg-muted"}`}
                >
                  {factsOf(r.method)?.title ?? r.method}
                </button>
              ))}
            </div>
          )}
          <ResultView key={result.parameters.join()} study={study} result={result} />
        </>
      )}
    </section>
  );
}
