/** What stands between the table and a result, each with its decision next to it. */

import type { ReactNode } from "react";
import { CircleAlert } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { METHOD_FACTS } from "./methodFacts";
import { independentRuns } from "./plan";
import { plural } from "./text";
import type { Study } from "./useStudy";

function Stop({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <Alert className="flex items-start gap-3 rounded-none border-0 border-b border-destructive/40 bg-destructive/10 px-4 py-3 text-foreground">
      <CircleAlert aria-hidden className="mt-0.5 size-4 shrink-0 text-destructive-text" />
      <div className="min-w-0 flex-1">
        <AlertTitle>{title}</AlertTitle>
        {children && <AlertDescription className="text-foreground/80">{children}</AlertDescription>}
      </div>
      {action && <div className="flex shrink-0 gap-2">{action}</div>}
    </Alert>
  );
}

/** A list can be as long as the table, so only the first ones are drawn. */
const LISTED = 200;

function ProblemList({ study, onShowRow }: { study: Study; onShowRow: (row: number) => void }) {
  const { rowProblems } = study;

  return (
    <Popover>
      <PopoverTrigger render={<Button variant="outline" size="sm" />}>Show them</PopoverTrigger>
      <PopoverContent align="end" className="max-h-80 w-96 gap-0 overflow-y-auto p-1">
        <ul aria-label="Rows that cannot be used">
          {rowProblems.slice(0, LISTED).map((p) => (
            <li key={p.row}>
              <Button variant="ghost" className="h-auto w-full justify-start px-3 py-2 text-left font-normal whitespace-normal" onClick={() => onShowRow(p.row)}>
                {p.problems.join(" ")}
              </Button>
            </li>
          ))}
        </ul>
        {rowProblems.length > LISTED && <p className="px-3 py-2 text-muted-foreground">And {(rowProblems.length - LISTED).toLocaleString("en")} more.</p>}
      </PopoverContent>
    </Popover>
  );
}

/** Some ids out of a long list. */
const some = (ids: number[]) => `${ids.slice(0, 12).join(", ")}${ids.length > 12 ? " and more" : ""}`;

export function Problems({ study, onShowRow }: { study: Study; onShowRow: (row: number) => void }) {
  const { columnProblems, rowProblems, match, design, badRange, orderError, view } = study;
  const errors = match?.errors ?? [];
  const missing = match?.missing ?? [];

  if (study.error) return <Stop title={study.error} />;

  if (columnProblems.length > 0) {
    return (
      <Stop title={columnProblems[0]}>
        {columnProblems.length > 1 && columnProblems.slice(1, 4).map((t) => <p key={t} className="mb-0!">{t}</p>)}
      </Stop>
    );
  }

  if (errors.length > 0) {
    return (
      <Stop title={errors[0]} action={<Button variant="outline" size="sm" onClick={study.leaveStudy}>Read it as an ordinary table</Button>}>
        {errors.length > 1 && (
          <>
            {errors.slice(1, 4).map((t) => <p key={t} className="mb-0!">{t}</p>)}
            {errors.length > 4 && <p>And {errors.length - 4} more.</p>}
          </>
        )}
      </Stop>
    );
  }

  if (match?.how === "order" && !view.orderAccepted) {
    return (
      <Stop
        title="The studio cannot check which row belongs to which run."
        action={<Button size="sm" onClick={() => study.setOrderAccepted(true)}>The order is the same</Button>}
      >
        This table has no run_id column and does not hold all the inputs. Are the rows in the same order as in the sampling design you downloaded?
      </Stop>
    );
  }

  if (design && missing.length > 0 && !view.leaveOut) {
    const othersFit = independentRuns(design).length > 0;

    return (
      <Stop
        title={`${plural(missing.length, "run")} of ${design.nRuns.toLocaleString("en")} ${missing.length === 1 ? "has" : "have"} no usable result: ${some(missing)}.`}
        action={othersFit && <Button size="sm" onClick={() => study.setLeaveOut(true)}>Leave {missing.length === 1 ? "it" : "them"} out</Button>}
      >
        {design.method === "random" ? "The other runs are still a random sample." : <>{METHOD_FACTS[design.method].title} needs every run. {othersFit
          ? "Without these runs, only methods that accept any random sample can be used."
          : `Run ${missing.length === 1 ? "it" : "them"} again, because no other method can use the rows of this design.`}</>}
      </Stop>
    );
  }

  if (rowProblems.length > 0 && !view.leaveOut) {
    const one = rowProblems.length === 1;
    const own = study.rows.fits ? study.rows.reading?.method : undefined;
    const correct = "correct your file and open it again.";

    return (
      <Stop
        title={`${plural(rowProblems.length, "row")} of ${study.table?.dataRows.length.toLocaleString("en")} cannot be used as ${one ? "it is" : "they are"}.`}
        action={
          <>
            <ProblemList study={study} onShowRow={onShowRow} />
            {own !== "efast" && <Button size="sm" onClick={() => study.setLeaveOut(true)}>Leave {one ? "it" : "them"} out</Button>}
          </>
        }
      >
        {rowProblems[0].problems[0]} {own === "efast"
          ? `eFAST needs every row, and no other method can use the rows of this design. So ${correct}`
          : `Leave ${one ? "this row" : "these rows"} out, or ${correct}`}
        {own === "sobol" && ` Sobol needs every row. Without ${one ? "this row" : "these rows"}, only methods that accept any random sample can be used.`}
      </Stop>
    );
  }

  if (badRange) return <Stop title={`${badRange.name}: ${badRange.error}.`}>Change it in the header of the column.</Stop>;

  return orderError ? <Stop title={orderError}>Change it under Settings.</Stop> : null;
}
