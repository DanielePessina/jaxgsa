/** Which methods to compute, and the button that computes them. */

import { useId } from "react";
import { Button } from "@/components/ui/button";
import { METHOD_FACTS, type MethodKey } from "./methodFacts";
import { Box, FIELD, plural } from "./ui";
import type { Study } from "./useStudy";

function MethodRow({ study, method }: { study: Study; method: MethodKey }) {
  const id = useId();
  const reason = study.unavailable(method);
  const facts = METHOD_FACTS[method];

  return (
    <li>
      <label className={`flex items-start gap-2.5 ${reason ? "" : "cursor-pointer"}`}>
        <input
          type="checkbox"
          className="mt-0.5 size-4 shrink-0 accent-primary"
          checked={reason === null && study.methods.includes(method)}
          disabled={reason !== null}
          aria-describedby={id}
          onChange={() => study.toggleMethod(method)}
        />
        <span>
          <span className={reason ? "text-muted-foreground" : "font-medium"}>{facts.title}</span>
          <span id={id} className="block text-muted-foreground">
            {reason ? `Not possible with this table: it ${reason}.` : facts.measures}
          </span>
        </span>
      </label>
    </li>
  );
}

function Order({ study }: { study: Study }) {
  const id = useId();

  return (
    <div className="space-y-1">
      <label htmlFor={id} className="flex items-center gap-2 font-medium">
        Polynomial order
        <input
          id={id}
          inputMode="numeric"
          className={`${FIELD} w-16 tabular-nums`}
          value={study.order}
          aria-invalid={study.orderError !== null}
          aria-describedby={`${id}-help`}
          onChange={(e) => study.setOrder(e.target.value)}
        />
      </label>
      <p id={`${id}-help`} className={study.orderError ? "text-destructive-text" : "text-muted-foreground"}>
        {study.orderError ?? "Used by PCE and Shapley. The fit lowers it when there are too few rows, and says so."}
      </p>
    </div>
  );
}

export function Setup({ study }: { study: Study }) {
  const { design, inputRanges, methods } = study;
  const own = study.complete && design ? [design.method] : [];
  const listed = [...own, ...study.givenMethods];
  const guessed = inputRanges.filter((r) => r.guessed).length;
  const badRange = inputRanges.find((r) => r.error);
  const canRound = inputRanges.some((r) => r.range.dist === "uniform");
  const rows = design ? study.usableRuns.length : (study.data?.rows.length ?? 0);

  return (
    <Box tone={study.ready ? "ask" : "plain"}>
      <h2 className="text-base font-medium">Methods</h2>
      <ul className="space-y-3">
        {listed.map((m) => <MethodRow key={m} study={study} method={m} />)}
      </ul>
      {!design && (
        <p className="text-muted-foreground">
          {study.designMethods.map((m) => METHOD_FACTS[m].title).join(", ")} need a run table made by the studio.
        </p>
      )}
      {study.usesOrder && <Order study={study} />}
      {!design && inputRanges.length > 0 && (
        <div className="space-y-2 border-t border-border pt-3">
          <p>
            {guessed > 0 && !study.confirmed ? (
              <>
                <strong className="font-medium">Check the ranges above the columns.</strong> {guessed === inputRanges.length ? "They are" : `${guessed} of them ${guessed === 1 ? "is" : "are"}`} a guess: the lowest and highest value in your table. If an input can go further, change its range. PCE, Shapley and PAWN results depend on it.
              </>
            ) : (
              "PCE, Shapley and PAWN use the ranges above the columns."
            )}
          </p>
          {canRound && guessed > 0 && (
            <Button type="button" size="sm" variant="outline" onClick={study.roundRanges}>Round the ranges outward</Button>
          )}
        </div>
      )}
      {badRange && <p className="text-destructive-text">{badRange.name}: {badRange.error}.</p>}
      <Button
        type="button"
        size="lg"
        className="w-full"
        disabled={!study.ready || methods.length === 0 || study.orderError !== null}
        onClick={() => void study.run()}
      >
        {!design && guessed > 0 && !study.confirmed ? "Use these ranges and compute" : "Compute"}
        {rows > 0 && study.ready ? ` (${plural(rows, "row")})` : ""}
      </Button>
      {methods.length === 0 && <p className="text-muted-foreground">Choose at least one method.</p>}
    </Box>
  );
}
