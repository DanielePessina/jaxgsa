/** What stands between the table and a result, each with its decision next to it. */

import { useState } from "react";
import { METHOD_FACTS } from "./methodFacts";
import { Box, Check, listText, plural } from "./ui";
import type { Study } from "./useStudy";

export function ErrorNote({ study }: { study: Study }) {
  return study.error ? (
    <Box tone="stop" role="alert">
      <p>{study.error}</p>
    </Box>
  ) : null;
}

const SHOWN = 6;

function Lines({ lines }: { lines: string[] }) {
  return (
    <Box tone="stop" role="alert">
      {lines.slice(0, SHOWN).map((t) => <p key={t}>{t}</p>)}
      {lines.length > SHOWN && <p>And {lines.length - SHOWN} more.</p>}
    </Box>
  );
}

function RowProblems({ study, onShowRow }: { study: Study; onShowRow: (row: number) => void }) {
  const { rowProblems, table } = study;
  const [all, setAll] = useState(false);
  const count = rowProblems.length;

  return (
    <Box tone={study.leaveOut ? "plain" : "stop"}>
      <p className="font-medium">
        {plural(count, "row")} of {table?.dataRows.length.toLocaleString("en")} cannot be used as {count === 1 ? "it is" : "they are"}.
      </p>
      <ul className={`space-y-1.5 ${all ? "max-h-64 overflow-auto" : ""}`} tabIndex={all ? 0 : undefined}>
        {(all ? rowProblems.slice(0, 500) : rowProblems.slice(0, 4)).map((p) => (
          <li key={p.row}>
            <button type="button" className="cursor-pointer text-left underline decoration-border underline-offset-4 hover:decoration-current" onClick={() => onShowRow(p.row)}>
              {p.problems.join(" ")}
            </button>
          </li>
        ))}
      </ul>
      {count > 4 && (
        <button type="button" className="cursor-pointer font-medium text-primary hover:underline" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show ${count > 500 ? "the first 500" : `all ${count}`}`}
        </button>
      )}
      <Check checked={study.leaveOut} onChange={study.setLeaveOut}>
        Leave {count === 1 ? "this row" : `these ${count.toLocaleString("en")} rows`} out
      </Check>
      {!study.leaveOut && <p className="text-muted-foreground">Or correct your file and replace the table.</p>}
    </Box>
  );
}

export function Problems({ study, onShowRow }: { study: Study; onShowRow: (row: number) => void }) {
  const { columnProblems, rowProblems, match, design } = study;
  const lines = [...(match?.errors ?? []), ...columnProblems];

  if (lines.length > 0) return <Lines lines={lines} />;

  if (!design) return rowProblems.length > 0 ? <RowProblems study={study} onShowRow={onShowRow} /> : null;

  const missing = match?.missing ?? [];

  return (
    <>
      {match?.how === "order" && (
        <Box tone={study.orderAccepted ? "plain" : "stop"}>
          <p>This table has no run_id column and does not hold all the inputs. The studio cannot check which row belongs to which run.</p>
          <Check checked={study.orderAccepted} onChange={study.setOrderAccepted}>
            The rows are in the same order as in the run table I downloaded
          </Check>
        </Box>
      )}
      {missing.length > 0 && (
        <Box tone={study.leaveOut ? "plain" : "stop"}>
          <p>
            {plural(missing.length, "run")} of {design.nRuns.toLocaleString("en")} {missing.length === 1 ? "has" : "have"} no usable result:{" "}
            {missing.slice(0, 12).join(", ")}
            {missing.length > 12 ? " and more" : ""}. {METHOD_FACTS[design.method].title} needs every run.
          </p>
          <Check checked={study.leaveOut} onChange={study.setLeaveOut}>
            Leave these runs out and use only the methods that accept any set of rows:{" "}
            {listText(study.givenMethods.map((m) => METHOD_FACTS[m].title))}
          </Check>
        </Box>
      )}
    </>
  );
}

/** Facts that change how the numbers read. They do not stop anything. */
export function Cautions({ study }: { study: Study }) {
  const uses = (list: string[]) => study.methods.some((m) => list.includes(m));
  const { outside, linked, doubts } = study;

  const lines = [
    ...doubts.slice(0, 6),
    ...outside.slice(0, 5).map((o) => `${plural(o.rows, "row")} ${o.rows === 1 ? "has" : "have"} a value of ${o.name} outside the range you gave.`),
    ...(uses(["pce", "shapley"])
      ? linked.slice(0, 3).map((l) => `${l.a} and ${l.b} move together in your table (correlation ${l.correlation.toFixed(2)}). PCE and Shapley here assume independent inputs.`)
      : []),
  ];

  const more = Math.max(0, doubts.length - 6) + Math.max(0, outside.length - 5) + (uses(["pce", "shapley"]) ? Math.max(0, linked.length - 3) : 0);

  return lines.length === 0 ? null : (
    <Box tone="care">
      {lines.map((l) => <p key={l}>{l}</p>)}
      {more > 0 && <p>And {more} more like these.</p>}
    </Box>
  );
}
