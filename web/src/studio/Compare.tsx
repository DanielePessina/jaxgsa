/** Every method side by side for one output. Bars compare the inputs within one method only. */

import { Meter } from "@base-ui/react/meter";
import { ArrowDown } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { ResultSlice } from "@/site/model";
import { yColumnLabel } from "@/site/model";
import { METHOD_FACTS } from "./methodFacts";
import { rankOrder, ranks } from "./ranking";
import { durationText, indexText } from "./text";
import type { MethodState } from "./useAnalyses";

export const sliceOf = (m: MethodState, output: string | undefined): ResultSlice | undefined =>
  m.result?.slices.find((s) => yColumnLabel(s.output, s.time) === output);

const intervalText = ({ low, high }: { low?: Float64Array; high?: Float64Array }, i: number) =>
  low && high && Number.isFinite(low[i]) ? `, 95% interval ${indexText(low[i], 3)} to ${indexText(high[i], 3)}` : "";

/** The interval as a thin line along the bar. */
function Range({ low = NaN, high = NaN, top }: { low?: number; high?: number; top: number }) {
  if (!Number.isFinite(low) || !Number.isFinite(high) || top <= 0) return null;
  const from = Math.max(0, low) / top;

  return <span aria-hidden className="absolute inset-y-0 my-auto h-px bg-foreground" style={{ left: `${100 * from}%`, width: `${100 * Math.max(0, high / top - from)}%` }} />;
}

export function Compare({ engine, methods, output, inputs }: { engine: string; methods: MethodState[]; output: string; inputs: string[] }) {
  const [by, setBy] = useState<string | null>(null);

  const columns = methods.flatMap((m) => {
    const facts = METHOD_FACTS[m.method];
    const main = sliceOf(m, output)?.columns.find((c) => c.key === facts.main);

    return main ? [{ key: m.method, title: facts.title, index: main.label, values: main.values, low: main.low, high: main.high, places: ranks(main.values), time: durationText(m.result?.milliseconds ?? 0), top: Math.max(...[...main.values, ...(main.high ?? [])].filter(Number.isFinite), 0) }] : [];
  });

  const sorted = columns.find((c) => c.key === by) ?? columns[0];

  if (!sorted) return null;

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm text-muted-foreground">
        # is the rank of the input in that method. A bar compares the inputs within one method. The methods measure different things, so their numbers are not on one scale.
        {columns.some((c) => c.key === "borgonovo" || c.key === "pawn") && " delta and PAWN stay a little above 0 for an input without any effect."}
        {columns.some((c) => c.low) && " The thin line on a bar is its 95% interval."}
      </p>
      <Table className="**:data-[slot=table-cell]:px-1.5 **:data-[slot=table-head]:px-1.5 **:data-[slot=table-cell]:first:pl-0 **:data-[slot=table-head]:first:pl-0 **:data-[slot=table-cell]:last:pr-0 **:data-[slot=table-head]:last:pr-0">
        <TableHeader>
          <TableRow>
            <TableHead className="h-14 align-bottom">Input</TableHead>
            {columns.map((c) => (
              <TableHead key={c.key} className="h-14 align-bottom" aria-sort={c === sorted ? "descending" : undefined}>
                <Button variant="ghost" className="-mx-1.5 h-auto w-[calc(100%+0.75rem)] flex-col items-start gap-0 relative px-1.5 py-1" onClick={() => setBy(c.key)}>
                  <span className="flex items-center gap-0.5 text-xs"><span className="sr-only">Sort by </span>{c.title}{c === sorted && <ArrowDown aria-hidden className="size-3" />}</span>
                  <span className="text-xs font-normal text-muted-foreground">{c.index}</span>
                </Button>
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rankOrder(sorted.values).map((i) => (
            <TableRow key={inputs[i]}>
              <TableCell className="max-w-32 truncate" title={inputs[i]}>{inputs[i]}</TableCell>
              {columns.map((c) => (
                <TableCell key={c.key} className="min-w-16">
                  <Meter.Root
                    value={Math.max(0, c.values[i] || 0)} max={c.top || 1} aria-label={`${inputs[i]}, ${c.title}`}
                    getAriaValueText={() => `${indexText(c.values[i])}, rank ${c.places[i] ?? "none"}${intervalText(c, i)}`}
                    className="flex flex-col gap-1"
                  >
                    <span className="flex items-baseline justify-between gap-1">
                      <span className="tabular-nums">{indexText(c.values[i], 2)}</span>
                      <span className="text-xs text-muted-foreground tabular-nums">{c.places[i] === null ? "" : `#${c.places[i]}`}</span>
                    </span>
                    <Meter.Track className="relative h-1.5 overflow-hidden rounded-full bg-muted">
                      <Meter.Indicator className="h-full rounded-full bg-chart-1" />
                      <Range low={c.low?.[i]} high={c.high?.[i]} top={c.top} />
                    </Meter.Track>
                  </Meter.Root>
                </TableCell>
              ))}
            </TableRow>
          ))}
          <TableRow className="text-muted-foreground">
            <TableCell>Time, {engine}</TableCell>
            {columns.map((c) => <TableCell key={c.key} className="tabular-nums">{c.time}</TableCell>)}
          </TableRow>
        </TableBody>
      </Table>
    </div>
  );
}
