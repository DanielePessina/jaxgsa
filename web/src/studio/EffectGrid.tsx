/** The opening view: every input in every method, for one output. A bar compares the inputs within one column only. */

import { Meter } from "@base-ui/react/meter";
import { ArrowDown, ArrowUpDown, LoaderCircle, TriangleAlert, X } from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import type { ResultColumn } from "@/site/model";
import { MethodHelpButton } from "./Help";
import { METHOD_FACTS, NO_INTERVALS } from "./methodFacts";
import { gridColumnKey, isInOrder, ranks, type RowOrder } from "./ranking";
import { Estimate, NumberView } from "./Numbers";
import { numberText, pText, shortText, spokenNumber } from "./numberText";
import { timeText } from "./text";
import { DOTTED, hatched, transportParts, type TransportParts } from "./TransportKey";
import { sliceOf, type MethodState } from "./useAnalyses";

/** With more inputs than this, a row is one line high. */
const TALL_ROWS = 6;

/** The browser writes smaller numbers as "7e-7", which is not valid in these attributes. The text of the bar has the exact number. */
const withoutPower = (v: number) => (Math.abs(v) < 1e-6 ? 0 : v);

/** Shown when the mouse or the keyboard reaches the column. A touch screen has neither, so there it always shows. */
const QUIET_ARROW = "opacity-0 group-focus-within:opacity-70 group-hover:opacity-70 [@media(hover:none)]:opacity-70";

/** A p-value beside its number. */
const QUIET_P = "text-[0.6875rem] whitespace-nowrap text-muted-foreground tabular-nums";

/** The room for it in a row of one line. */
const P_WIDTH = 48;

/** One index of every input, ready to draw. */
interface Bars {
  title: string;
  shown: ResultColumn | null;
  places: (number | null)[];
  /** The two parts of the bar and the noise floor. Optimal transport only. */
  parts: TransportParts | null;
  /** The p-value of every input. HSIC only. */
  p: Float64Array | null;
  /** The ends of the bars and intervals of the column. Zero is always between them. */
  bottom: number;
  top: number;
}

interface GridColumn extends Bars {
  key: string;
  state: MethodState;
  /** The first column of its method carries the name and the state. */
  first: boolean;
}

export function barsOf(title: string, shown: ResultColumn | null, parts: TransportParts | null, p: Float64Array | null = null): Bars {
  const ends = [...(shown?.values ?? []), ...(shown?.low ?? []), ...(shown?.high ?? []), parts?.floor ?? 0].filter(Number.isFinite);

  return { title, shown, parts, p, places: shown ? ranks(shown.values) : [], bottom: Math.min(0, ...ends), top: Math.max(0, ...ends) };
}

/** One column per method, with the index that ranks the inputs. A single method has room for all its indices. */
function columnsOf(methods: MethodState[], output: string): GridColumn[] {
  return methods.flatMap((state) => {
    const { main } = METHOD_FACTS[state.method];
    const slice = sliceOf(state, output)?.columns ?? [];
    const whole = transportParts(slice);
    // The noise floor is a mark in the bars, and a p-value stands beside its number. They need no column of their own.
    const all = slice.filter((c) => c.key !== "ot_dummy" && c.key !== "p_values");
    const p = slice.find((c) => c.key === "p_values")?.values ?? null;
    const ranked = all.filter((c) => c.key === main);
    const found = methods.length === 1 ? [...ranked, ...all.filter((c) => c.key !== main)] : ranked;

    return (found.length > 0 ? found : [null]).map((shown, i) => ({
      ...barsOf(state.title, shown, shown?.key === main ? whole : null, shown?.key === main ? p : null),
      key: gridColumnKey(state.method, shown?.key ?? ""), state, first: i === 0,
    }));
  });
}

/** What stands between a method and its numbers, with the button that solves it. */
function Missing({ state, output }: { state: MethodState; output: string }) {
  const skipped = state.skipped.get(output);

  if (skipped) return <>Left out: {skipped}.</>;
  const failure = state.failures.get(output);

  if (failure !== undefined && state.status !== "computing") return <><span role="alert" className="text-destructive-text">{failure}</span><Button variant="outline" size="xs" onClick={state.retry}>Try again</Button></>;

  if (state.status === "offered" || state.status === "partly") return <>Takes about {timeText(state.seconds)}.<Button variant="outline" size="xs" onClick={state.start}>Compute</Button></>;

  if (state.status === "stopped") return <>Stopped.<Button variant="outline" size="xs" onClick={state.start}>Compute</Button></>;

  return <><span className="flex items-center gap-1.5"><LoaderCircle aria-hidden className="size-3.5 animate-spin" /> Computing</span>{state.late && "It takes longer than expected."}{state.canStop && <Button variant="outline" size="xs" onClick={state.stop}>Stop</Button>}</>;
}

/** The intervals follow the numbers, so their state has a line of its own. The line is there from the start. */
function IntervalNote({ state: { intervals, title } }: { state: MethodState }) {
  const start = (text: string, long: string) => (
    <Button variant="outline" size="xs" className="min-w-0 shrink px-1.5" aria-label={`${title}: ${long}`} title={long} onClick={intervals.start}><span className="truncate">{text}</span></Button>
  );

  switch (intervals.status) {
    case "computing":
      return (
        <>
          <LoaderCircle aria-hidden className="mr-1.5 size-3 shrink-0 animate-spin" />
          <span className="truncate" title="Computing the 95% intervals">{intervals.share === null ? "Intervals" : <><span className="sr-only">Intervals </span>{Math.floor(100 * intervals.share)}%</>}</span>
          {intervals.canStop && <Button variant="ghost" size="icon-xs" className="ml-auto shrink-0" aria-label={`Stop the intervals of ${title}`} title="Stop" onClick={intervals.stop}><X aria-hidden /></Button>}
        </>
      );

    case "offered": {
      const time = timeText(intervals.seconds);

      return start(`Add ± (${time.replace(" seconds", " s").replace(/ minutes?/, " min")})`, `add the 95% intervals, about ${time}`);
    }

    case "stopped":
      return start("Add ±", "add the 95% intervals");
    case "failed":
      return start("Try again", "the intervals failed, try again");
    case "done":
      return "95% intervals";
    default:
      return "No intervals";
  }
}

export function Cell({ column: { shown, places, parts, p, bottom, top, title }, at, input, colour, tall }: { column: Bars; at: number; input: string; colour: string; tall: boolean }) {
  if (!shown) return null;
  const value = shown.values[at];
  const [low, high] = [shown.low?.[at] ?? NaN, shown.high?.[at] ?? NaN];
  const known = Number.isFinite(low) && Number.isFinite(high);
  const place = places[at];
  const part = (v: number) => (top > bottom ? (100 * (v - bottom)) / (top - bottom) : 0);
  const between = (from: number, to: number) => ({ left: `${part(from)}%`, width: `${part(to) - part(from)}%` });
  const size = Math.max(top, -bottom);
  const decimals = size >= 100 ? 0 : size >= 10 ? 1 : 2;
  const split = parts && `shift of the mean ${shortText(parts.shift[at])}, change of the spread or the shape ${shortText(parts.spread[at])}, noise floor ${shortText(parts.floor)}`;
  const chance = p && `p = ${pText(p[at])}`;
  // One width for the numbers of a column, so that its bars start in one line.
  const longest = tall ? 0 : Math.max(...Array.from(shown.values, (v) => numberText(v, decimals).length));

  return (
    <Meter.Root
      value={value || 0} min={bottom} max={top > bottom ? top : bottom + 1} aria-label={`${input}, ${title} ${shown.label}`}
      aria-valuenow={withoutPower(value || 0)} aria-valuemin={withoutPower(bottom)} aria-valuemax={withoutPower(top > bottom ? top : bottom + 1)}
      title={[split, chance, known && `95% interval ${shortText(low, 6)} to ${shortText(high, 6)}`].filter(Boolean).join("; ") || undefined}
      getAriaValueText={() => `${spokenNumber(value)}, rank ${place ?? "none"}${known ? `, 95% interval ${spokenNumber(low)} to ${spokenNumber(high)}` : ""}${split ? `, ${split}` : ""}${chance ? `, ${chance}` : ""}`}
      className={tall ? "grid grid-cols-[1fr_auto] items-center gap-x-2.5 gap-y-1" : "grid items-center gap-x-2"}
      style={tall ? undefined : { gridTemplateColumns: `${14 + 4.6 * longest}px 1fr auto${chance ? " auto" : ""}` }}
    >
      {!tall && <span className="text-[0.8125rem] font-semibold whitespace-nowrap tabular-nums"><NumberView value={value} decimals={decimals} /></span>}
      <Meter.Track className={`relative border-b border-foreground/25 ${parts ? "h-3" : "h-2"}`}>
        <Meter.Indicator className="absolute h-full opacity-85" style={{ background: colour, ...between(Math.min(0, value || 0), Math.max(0, parts ? parts.shift[at] || 0 : value || 0)) }} />
        {parts && <span aria-hidden className="absolute h-full" style={{ ...hatched(colour), ...between(parts.shift[at] || 0, value || 0) }} />}
        {parts && <span aria-hidden className={`absolute -inset-y-1 ${DOTTED}`} style={{ left: `${part(parts.floor)}%` }} />}
        {bottom < 0 && <span aria-hidden className="absolute -inset-y-0.5 w-px bg-foreground/40" style={{ left: `${part(0)}%` }} />}
        {known && <span aria-hidden className="absolute -inset-y-0.5 border-x border-foreground bg-[linear-gradient(var(--foreground),var(--foreground))] bg-[length:100%_1px] bg-center bg-no-repeat" style={{ ...between(low, high), minWidth: 1 }} />}
      </Meter.Track>
      {chance && !tall && <span className={QUIET_P}>{chance}</span>}
      <span className={`flex items-center justify-center rounded-full text-[0.6875rem] font-medium tabular-nums ${tall ? "size-5" : "size-4.5"} ${place === 1 ? "font-semibold text-foreground" : "text-muted-foreground"}`}>{place ?? "–"}</span>
      {tall && <span className="col-span-2 flex h-5 items-center text-[0.8125rem] tabular-nums"><Estimate value={value} low={low} high={high} decimals={decimals} />{chance && <span className={`ml-2 ${QUIET_P}`}>{chance}</span>}</span>}
    </Meter.Root>
  );
}

/** A long name loses its first word where the columns are narrow. A screen reader still gets all of it. */
function ShortTitle({ method }: { method: MethodState["method"] }) {
  const { title } = METHOD_FACTS[method];

  return method === "optimal_transport" ? <><span className="sr-only">Optimal </span><span className="capitalize">transport</span></> : title;
}

interface EffectGridProps {
  methods: MethodState[];
  output: string;
  inputs: string[];
  selected: string | null;
  /** Null before the first result: the order of the table. */
  order: RowOrder | null;
  onSort: (column: string, values: ArrayLike<number>) => void;
  colourOf: (input: string) => string;
  onSelect: (input: string) => void;
  onOpen: (method: string) => void;
}

export function EffectGrid({ methods, output, inputs, selected, order, onSort, colourOf, onSelect, onOpen }: EffectGridProps) {
  const columns = columnsOf(methods, output);
  const rows = order?.rows ?? inputs.map((_, i) => i);
  // After a change of the output, the order that the user chose can stand without a column that explains it.
  const sorted = columns.find((c) => c.key === order?.by && c.shown && isInOrder(rows, c.shown.values));
  const single = methods.length === 1;
  const tall = inputs.length <= TALL_ROWS;
  // One height from the start, so the rows and the plot stay in place while results and intervals arrive.
  const height = tall ? "h-[61px]" : "h-[29px]";
  const narrow = columns.length > 4;
  // Five columns fit beside the table on a small screen. More of them scroll, so then each gets more room.
  const room = columns.length === 5 ? 104 : 144;
  // In one line, the p-value stands between the bar and the rank. The column is wide before the numbers are there.
  const hasP = (c: GridColumn) => !tall && c.first && c.state.method === "hsic";
  const line = `${narrow ? "px-1.5" : "px-3"} align-top`;

  const sorter = (c: GridColumn): ReactNode => c.shown && (
    <Button variant="ghost" size="xs" aria-pressed={c === sorted} className={`h-5 gap-0.5 text-muted-foreground @max-[42rem]:px-0 ${narrow ? "px-0" : "px-1"} ${single ? "" : "ml-auto"} ${c.first ? "" : "text-sm font-semibold text-foreground"}`} onClick={() => c.shown && onSort(c.key, c.shown.values)}>
      <span className="sr-only">Sort by {c.state.title} </span>{single ? c.shown.label : <span className="sr-only">{c.shown.label}</span>}{c === sorted ? <ArrowDown aria-hidden /> : <ArrowUpDown aria-hidden className={QUIET_ARROW} />}
    </Button>
  );

  const head = (c: GridColumn): ReactNode => (
    <div className="flex h-full flex-col items-start gap-1 py-2 text-xs font-normal text-muted-foreground">
      <span className={`flex w-full items-center ${narrow ? "gap-0.5" : "gap-1"}`} data-tour={c === columns[0] ? "method" : undefined}>
        {c.first && (
          <button type="button" onClick={() => onOpen(c.state.method)} className={`min-w-0 cursor-pointer truncate rounded-sm ${narrow ? "text-[0.8125rem]" : "text-sm"} font-semibold text-foreground underline decoration-foreground/35 underline-offset-4 outline-none hover:decoration-foreground focus-visible:ring-2 focus-visible:ring-ring`}>
            <span className="sr-only">Details of </span>{narrow ? <ShortTitle method={c.state.method} /> : c.state.title}
          </button>
        )}
        {c.first && <MethodHelpButton method={c.state.method} />}
        {(c.state.result?.warnings ?? []).length > 0 && c.first && <span title="Check this result: open the details" className="text-output-text"><TriangleAlert aria-hidden className="size-3.5" /><span className="sr-only">Check this result</span></span>}
        {!narrow && sorter(c)}
      </span>
      {c.first && (
        <span className="flex h-6 w-full items-center gap-1">
          {!single && METHOD_FACTS[c.state.method].symbol !== c.state.title && <span className="shrink-0">{METHOD_FACTS[c.state.method].symbol}</span>}
          {c.shown && c.state.intervals.status !== "done" && !NO_INTERVALS.has(c.state.method) && <IntervalNote state={c.state} />}
          {narrow && sorter(c)}
        </span>
      )}
    </div>
  );

  return (
    <div data-tour="grid" className={`@container ${tall ? "max-h-[52dvh]" : "max-h-[43dvh]"} shrink-0 in-data-whole:max-h-none in-data-whole:[container-type:normal] overflow-auto rounded-lg border bg-card outline-none focus-visible:ring-2 focus-visible:ring-ring`} tabIndex={0} role="region" aria-label="All inputs and methods">
      <table className="w-full table-fixed border-separate border-spacing-0 text-left text-sm" style={{ minWidth: (narrow ? 128 : 144) + columns.length * room + (columns.some(hasP) ? P_WIDTH : 0) }}>
        <thead className="sticky top-0 z-10 bg-card">
          <tr>
            <th className={`${narrow ? "w-32" : "w-36"} sticky left-0 border-b bg-card px-3 align-bottom text-xs font-normal text-muted-foreground`}><span className="block pb-2">Input</span></th>
            {columns.map((c) => <th key={c.key} className={`group ${line} border-b ${c.shown ? "" : "bg-muted/40"}`} style={hasP(c) ? { width: room + P_WIDTH } : undefined} aria-sort={c === sorted ? "descending" : undefined}>{head(c)}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((i, at) => {
            const input = inputs[i];
            const on = input === selected;

            return (
              <tr key={input} onClick={() => onSelect(input)} className={`cursor-pointer ${height} ${on ? "bg-accent" : "bg-card hover:bg-muted"}`}>
                <th scope="row" className={`sticky left-0 z-[5] bg-inherit px-3 ${tall ? "py-2" : "py-1"} text-[0.8125rem]`}>
                  <button type="button" aria-pressed={on} title={input} onClick={() => onSelect(input)} className={`flex w-full cursor-pointer items-center gap-2 rounded-sm text-left outline-none focus-visible:ring-2 focus-visible:ring-ring ${on ? "font-semibold" : "font-medium"}`}>
                    <span aria-hidden className="size-2 shrink-0 rounded-xs" style={{ background: colourOf(input) }} />
                    <span className="sr-only">Plot </span><span className={tall ? "line-clamp-2" : "truncate"}>{input}</span>
                  </button>
                </th>
                {columns.map((c) =>
                  c.shown ? (
                    <td key={c.key} className={`${line} ${tall ? "py-2" : "py-1"} align-middle!`}><Cell column={c} at={i} input={input} colour={colourOf(input)} tall={tall} /></td>
                  ) : at === 0 ? (
                    <td key={c.key} rowSpan={rows.length} className={`${line} cursor-default bg-[color-mix(in_oklab,var(--muted)_40%,var(--card))] py-2 text-xs text-muted-foreground`} onClick={(e) => e.stopPropagation()}>
                      <div className="flex flex-col items-start gap-2"><Missing state={c.state} output={output} /></div>
                    </td>
                  ) : null,
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
