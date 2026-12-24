/** The rows of the table: one input against the output, with the middle of the output along the input. */

import { useMemo } from "react";
import { CartesianGrid, Line, LineChart, useXAxisScale, useYAxisScale, XAxis, YAxis } from "recharts";
import { ChartContainer } from "@/components/ui/chart";
import { MAX_DOTS, roundTicks, sliceMedians, thinned, type Point } from "./scatter";
import { axisText } from "./numberText";

/** All points as one shape. One element per point would make a large table slow. */
function Dots({ points, colour }: { points: Point[]; colour: string }) {
  const x = useXAxisScale();
  const y = useYAxisScale();

  if (!x || !y) return null;
  const place = (v: number | undefined) => (v ?? 0).toFixed(1);

  return (
    <path
      d={points.map((p) => `M${place(x(p.x))} ${place(y(p.y))}h0`).join("")}
      fill="none" stroke={colour} strokeLinecap="round" strokeWidth={points.length > 1500 ? 3 : 5} strokeOpacity={0.5}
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

export default function DataPlot({ x, y, input, output, colour, unit, total }: { x: Float64Array; y: Float64Array; input: string; output: string; colour: string; unit: string; total: number }) {
  const points = useMemo(() => thinned(x, y), [x, y]);
  const middle = useMemo(() => sliceMedians(x, y), [x, y]);
  const [across, up] = useMemo(() => [axis(x, 6), axis(y, 5)], [x, y]);
  const rows = x.length.toLocaleString("en");

  return (
    <figure className="flex min-h-64 flex-1 flex-col gap-2" aria-label={`${output} against ${input}`}>
      <ChartContainer className="aspect-auto min-h-0 w-full flex-1" config={{}}>
        <LineChart data={middle.points} margin={{ left: 0, right: 12, top: 8, bottom: 0 }} accessibilityLayer={false}>
          <CartesianGrid vertical={false} />
          <XAxis type="number" dataKey="x" {...across} tickLine={false} tickMargin={6} height={24} />
          <YAxis type="number" dataKey="y" {...up} tickLine={false} axisLine={false} width={Math.max(60, 12 + 8 * Math.max(...up.ticks.map((t) => up.tickFormatter(t).length)))} />
          <Dots points={points} colour={colour} />
          <Line dataKey="y" stroke="var(--foreground)" strokeWidth={2} dot={{ r: 3.5, fill: "var(--card)", stroke: "var(--foreground)", strokeWidth: 2 }} isAnimationActive={false} />
        </LineChart>
      </ChartContainer>
      <figcaption className="text-xs text-muted-foreground">
        {x.length > MAX_DOTS ? `Dots: ${MAX_DOTS.toLocaleString("en")} of ${rows} ${unit}s, picked evenly over the table. ` : `Dots: ${rows} ${unit}s. `}
        Line: median output {middle.levels ? `at each level of ${input}` : `in ${middle.points.length} slices with equal numbers of ${unit}s`}
        {x.length > MAX_DOTS && `, from all ${rows}`}.
        {total > x.length && ` The other ${(total - x.length).toLocaleString("en")} ${unit}s repeat values of these.`}
      </figcaption>
    </figure>
  );
}
