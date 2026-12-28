/** The rows of the table: one input against the output, with the median of the output along the input, or its mean and spread. */

import { useMemo, type ReactNode } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ReferenceArea, ReferenceLine, useXAxisScale, useYAxisScale, XAxis, YAxis } from "recharts";
import { ChartContainer } from "@/components/ui/chart";
import { MAX_DOTS, roundTicks, sliceMedians, sliceSpreads, thinned, type Point } from "./scatter";
import { axisText } from "./numberText";

/** All points as one shape. One element per point would make a large table slow. */
function Dots({ points, colour, opacity }: { points: Point[]; colour: string; opacity: number }) {
  const x = useXAxisScale();
  const y = useYAxisScale();

  if (!x || !y) return null;
  const place = (v: number | undefined) => (v ?? 0).toFixed(1);

  return (
    <path
      d={points.map((p) => `M${place(x(p.x))} ${place(y(p.y))}h0`).join("")}
      fill="none" stroke={colour} strokeLinecap="round" strokeWidth={points.length > 1500 ? 3 : 5} strokeOpacity={opacity}
    />
  );
}

function axis(values: Float64Array, count: number) {
  const low = values.reduce((a, v) => Math.min(a, v), Infinity);
  const high = values.reduce((a, v) => Math.max(a, v), -Infinity);
  const ticks = roundTicks(low, high, count);
  // A little room beyond the first and last value, and never a whole empty step.
  const room = (high - low || 1) / 40;

  const shown = ticks.filter((t) => t >= low - room && t <= high + room);

  const text = axisText(shown);

  return { tickFormatter: text, domain: [Math.max(ticks[0], low - room), Math.min(ticks[ticks.length - 1], high + room)].map((v, i) => (ticks.length > 1 ? v : v + (i ? 1 : -1) * room)), ticks: shown, allowDataOverflow: true };
}

const Swatch = ({ children, text }: { children: ReactNode; text: string }) => (
  <span className="inline-flex items-center gap-1.5"><svg aria-hidden width="22" height="12">{children}</svg>{text}</span>
);

const MEAN = { stroke: "var(--foreground)", strokeWidth: 1.5, strokeDasharray: "7 4" };

const EDGE = { stroke: "var(--foreground)", strokeOpacity: 0.45, strokeDasharray: "2 3" };

/** What the marks of the plot with the spread stand for. */
function SpreadKey({ colour, slice }: { colour: string; slice: string }) {
  return (
    <span className="flex flex-wrap gap-x-4 gap-y-1">
      <Swatch text={`mean ${slice}`}><path d="M0 6h22" stroke="var(--foreground)" strokeWidth="2" /></Swatch>
      <Swatch text={`middle 80% ${slice}`}><rect x="0.5" y="1" width="21" height="10" fill={colour} fillOpacity="0.24" stroke={colour} /></Swatch>
      <Swatch text="mean of all rows"><path d="M0 6h22" {...MEAN} /></Swatch>
      <Swatch text="middle 80% of all rows"><rect x="0.5" y="1" width="21" height="10" fill="var(--foreground)" fillOpacity="0.08" {...EDGE} /></Swatch>
    </span>
  );
}

/** The line and the bands: the median alone, or how the mean and the spread move away from those of all rows. */
export type PlotView = "median" | "spread";

interface DataPlotProps {
  x: Float64Array;
  y: Float64Array;
  input: string;
  output: string;
  colour: string;
  unit: string;
  total: number;
  view: PlotView;
}

export default function DataPlot({ x, y, input, output, colour, unit, total, view }: DataPlotProps) {
  const points = useMemo(() => thinned(x, y), [x, y]);
  const middle = useMemo(() => sliceMedians(x, y), [x, y]);
  const spread = useMemo(() => (view === "spread" ? sliceSpreads(x, y) : null), [x, y, view]);
  const [across, up] = useMemo(() => [axis(x, 6), axis(y, 5)], [x, y]);
  const rows = x.length.toLocaleString("en");
  const count = spread ? spread.slices.length : middle.points.length;
  // The chart takes one kind of point: the line, with the band around it where there is one.
  const line: (Point & { band?: [number, number] })[] = spread ? spread.slices.map((s) => ({ x: s.x, y: s.mean, band: s.band })) : middle.points;
  const slices = (spread ?? middle).levels ? `at each level of ${input}` : `in ${count} slices with equal numbers of ${unit}s`;

  return (
    <figure className="flex min-h-64 flex-1 flex-col gap-2" aria-label={`${output} against ${input}`}>
      <ChartContainer className="aspect-auto min-h-0 w-full flex-1" config={{}}>
        <ComposedChart data={line} margin={{ left: 0, right: 12, top: 8, bottom: 0 }} accessibilityLayer={false}>
          <CartesianGrid vertical={false} />
          <XAxis type="number" dataKey="x" {...across} tickLine={false} tickMargin={6} height={24} />
          <YAxis type="number" dataKey="y" {...up} tickLine={false} axisLine={false} width={Math.max(60, 12 + 8 * Math.max(...up.ticks.map((t) => up.tickFormatter(t).length)))} />
          {spread && <ReferenceArea y1={spread.all.band[0]} y2={spread.all.band[1]} fill="var(--foreground)" fillOpacity={0.08} stroke="none" />}
          {spread?.all.band.map((v, i) => <ReferenceLine key={i ? "high" : "low"} y={v} {...EDGE} />)}
          {spread && <Area dataKey="band" type="linear" fill={colour} fillOpacity={0.24} stroke={colour} strokeWidth={1.5} activeDot={false} isAnimationActive={false} />}
          <Dots points={points} colour={colour} opacity={spread ? 0.28 : 0.5} />
          {spread && <ReferenceLine y={spread.all.mean} {...MEAN} />}
          <Line dataKey="y" type="linear" stroke="var(--foreground)" strokeWidth={2} dot={{ r: count > 8 ? 2.5 : 3.5, fill: "var(--card)", stroke: "var(--foreground)", strokeWidth: 2 }} isAnimationActive={false} />
        </ComposedChart>
      </ChartContainer>
      <figcaption className="flex flex-col gap-1.5 text-xs text-muted-foreground">
        {spread && <SpreadKey colour={colour} slice={spread.levels ? "at each level" : "in each slice"} />}
        <span>
          {x.length > MAX_DOTS ? `Dots: ${MAX_DOTS.toLocaleString("en")} of ${rows} ${unit}s, picked evenly over the table. ` : `Dots: ${rows} ${unit}s. `}
          {spread ? "Mean and middle 80%:" : "Line: median output"} {slices}
          {x.length > MAX_DOTS && `, from all ${rows}`}.
          {total > x.length && ` The other ${(total - x.length).toLocaleString("en")} ${unit}s repeat values of these.`}
        </span>
      </figcaption>
    </figure>
  );
}
