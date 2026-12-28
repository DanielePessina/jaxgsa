/** Optimal transport of one output at one time, beside all times and all outputs together. */

import { LoaderCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { ResultColumn, ResultSlice } from "@/site/model";
import { barsOf, Cell } from "./EffectGrid";
import { rankOrder } from "./ranking";
import { durationText, listText, plural, timeText } from "./text";
import { transportParts } from "./TransportKey";
import { MAX_SECONDS } from "./engines";
import { JOINT_RESAMPLES, type JointColumn, type JointWork } from "./useJoint";
import type { Study } from "./useStudy";

/** The link at the top of the page goes here. */
export const JOINT_ID = "several-outputs";

const barsFrom = (title: string, columns: ResultColumn[]) => barsOf(title, columns.find((c) => c.key === "ot") ?? null, transportParts(columns));

/** The state of one click of work, with its button. `what` tells a screen reader which numbers it is about. */
function Work({ work, name, what, took }: { work: JointWork; name: string; what: string; took: number }) {
  const button = (text: string, onClick: () => void) => <Button variant="outline" size="xs" aria-label={`${text}: ${what}`} onClick={onClick}>{text}</Button>;

  switch (work.status) {
    case "done":
      return `${name} (${plural(JOINT_RESAMPLES, "resample")}, ${durationText(took)})`;
    case "computing":
      return (
        <>
          <span className="flex items-center gap-1.5"><LoaderCircle aria-hidden className="size-3 animate-spin" />{name}{work.share !== null && `, ${Math.floor(100 * work.share)}%`}</span>
          {button("Stop", work.stop)}
        </>
      );
    case "failed":
      return <><span role="alert" className="text-destructive-text">{work.error}</span>{button("Try again", work.start)}</>;
    case "long":
      return `${name}: not offered, because they take more than ${timeText(MAX_SECONDS)} with this many rows and inputs.`;
    case "offered":
      return <>{button(`Compute ${name.replace("95% ", "")}`, work.start)}<span>{work.seconds < 1 ? "less than 1 second" : `about ${timeText(work.seconds)}`}</span></>;
  }
}

/** Python warns about these solves too. */
export function Unsolved({ column: { title, result, drawn } }: { column: Pick<JointColumn, "title" | "result" | "drawn"> }) {
  const parts = [result && { ...result, name: "indices" }, drawn && { ...drawn, name: "intervals" }].flatMap((p) => (p && p.unsolved > 0 ? [`${p.unsolved.toLocaleString("en")} of ${plural(p.solves, "solve")} for the ${p.name}`] : []));
  const dropped = drawn?.droppedDraws ?? 0;

  return (
    <>
      {parts.length > 0 && <p role="alert">{title}: {listText(parts)} stopped before the tolerance was reached. These numbers are less exact.</p>}
      {dropped > 0 && <p>{title}: {plural(dropped, "draw")} gave no number and {dropped === 1 ? "is" : "are"} left out of the intervals.</p>}
    </>
  );
}

export function JointTable({ study, slice }: { study: Study; slice: ResultSlice }) {
  const { joint, output, outputs, problem } = study;

  if (!problem || !output) return null;
  const one = barsFrom("this output", slice.columns);
  const severalTimes = outputs.filter((o) => o.output === output.output).length > 1;

  const drawn = joint.map(({ title, result, drawn: found }) =>
    result ? barsFrom(title, result.columns.map((c) => ({ ...c, ...found?.conf[c.key] }))) : null);

  const cell = "px-2.5 py-2 align-middle";

  return (
    <section id={JOINT_ID} tabIndex={-1} aria-label="Several outputs together" className="flex flex-col gap-2 outline-none">
      <h3 className="text-sm font-medium">Several outputs together</h3>
      <p className="text-sm text-muted-foreground">Each row of the table is one point, with one coordinate per time or output. ot is then how far the whole cloud of points moves when an input is known. Every coordinate counts the same.</p>
      <div className="overflow-x-auto rounded-lg border bg-card" tabIndex={0} role="region" aria-label="Table of several outputs together">
        <table className="w-full table-fixed border-separate border-spacing-0 text-left text-sm" style={{ minWidth: 96 + 140 * (1 + joint.length) }}>
          <thead>
            <tr className="align-top">
              <th className="sticky left-0 z-[1] w-24 border-b bg-card px-3 py-2 text-xs font-normal text-muted-foreground">Input</th>
              <th className="border-b px-2.5 py-2 font-semibold">{output.output}{severalTimes && ` at time ${output.time}`}</th>
              {joint.map((c) => (
                <th key={c.title} className="border-b px-2.5 py-2 font-semibold">
                  {c.title}
                  {c.result && <span className="mt-1 flex flex-col items-start gap-1 text-xs font-normal text-muted-foreground"><Work work={c.intervals} name="95% intervals" what={c.title} took={c.drawn?.milliseconds ?? 0} /></span>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rankOrder(one.shown?.values ?? []).map((i, at) => {
              const input = problem.names[i];
              const bar = { at: i, input, colour: study.colourOf(input), tall: true };

              return (
                <tr key={input}>
                  <th scope="row" className="sticky left-0 z-[1] bg-card px-3 py-2 align-middle text-[0.8125rem] font-medium">
                    <span className="flex items-center gap-2"><span aria-hidden className="size-2 shrink-0 rounded-xs" style={{ background: bar.colour }} /><span className="line-clamp-2" title={input}>{input}</span></span>
                  </th>
                  <td className={cell}><Cell column={one} {...bar} /></td>
                  {joint.map((c, k) => {
                    const bars = drawn[k];

                    if (bars) return <td key={c.title} className={cell}><Cell column={bars} {...bar} /></td>;

                    return at === 0 ? (
                      <td key={c.title} rowSpan={problem.names.length} className="bg-[color-mix(in_oklab,var(--muted)_40%,var(--card))] px-2.5 py-2 align-top text-xs text-muted-foreground">
                        <span className="flex flex-col items-start gap-2"><Work work={c.indices} name="indices" what={c.title} took={0} /></span>
                      </td>
                    ) : null;
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="flex flex-col gap-1 text-xs text-muted-foreground">
        {joint.map((c) => <Unsolved key={c.title} column={c} />)}
        <p>Each column has its own scale and its own noise floor. The intervals of several outputs use {JOINT_RESAMPLES} resamples, whatever the setting is. The exported files do not hold these columns.</p>
      </div>
    </section>
  );
}
