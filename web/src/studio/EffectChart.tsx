/** The inputs ranked by one method, as a library chart. */

import { Bar, BarChart, ErrorBar, LabelList, ReferenceLine, XAxis, YAxis } from "recharts";
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import type { AnalysisResult, ResultColumn, ResultSlice } from "@/site/model";
import { factsOf } from "./methodFacts";
import { CHART_ROWS, rankOrder } from "./ranking";
import { Estimate } from "./Numbers";
import { numberText } from "./numberText";

const LABEL_WIDTH = 160;

/** The bar and its interval. The library wants the interval as distances from the value. The value may lie outside it. */
function bar(column: ResultColumn | undefined, i: number) {
  const value = column?.values[i] ?? NaN;
  const low = column?.low?.[i] ?? NaN;
  const high = column?.high?.[i] ?? NaN;

  if (!Number.isFinite(value)) return { value: null, range: undefined, least: 0, most: 0 };

  return Number.isFinite(low) && Number.isFinite(high)
    ? { value, range: [value - low, high - value], least: Math.min(value, low), most: Math.max(value, high) }
    : { value, range: undefined, least: value, most: value };
}

export default function EffectChart({ result, slice }: { result: AnalysisResult; slice: ResultSlice }) {
  const main = slice.columns.find((c) => c.key === factsOf(result.method)?.main) ?? slice.columns[0];
  const other = slice.columns.find((c) => c.key === "S1" && c !== main);

  const data = rankOrder(main.values).slice(0, CHART_ROWS).map((i) => {
    const [first, second] = [bar(main, i), bar(other, i)];

    return {
      name: result.parameters[i],
      main: first.value, mainRange: first.range, mainMost: first.most,
      other: second.value, otherRange: second.range,
      least: Math.min(first.least, second.least), most: Math.max(first.most, second.most),
    };
  });

  const widest = Math.max(...data.map((d) => d.name.length));
  const lowest = Math.min(0, ...data.map((d) => d.least));
  const highest = Math.max(0, ...data.map((d) => d.most)) || 1;
  // An empty bar behind the interval, so that the number stands clear of it. The library drops the label of a bar of 0.
  const rows = data.map((d) => ({ ...d, room: Math.max(highest / 1e4, d.mainMost - Math.max(0, d.main ?? 0)) }));
  const line = { direction: "x", width: 5, strokeWidth: 1.25, stroke: "var(--foreground)", isAnimationActive: false } as const;

  return (
    <ChartContainer
      className="aspect-auto w-full shrink-0"
      style={{ height: data.length * (other ? 40 : 32) + (other ? 40 : 8) }}
      config={{ main: { label: main.label, color: "var(--chart-1)" }, other: { label: other?.label, color: "var(--chart-2)" } }}
    >
      <BarChart data={rows} layout="vertical" margin={{ left: 0, right: 72, top: 0, bottom: 0 }} barGap={2} barCategoryGap="22%" accessibilityLayer>
        <XAxis type="number" hide domain={[lowest, highest]} />
        <YAxis
          type="category" dataKey="name" width={Math.min(LABEL_WIDTH, 12 + widest * 7)} interval={0} tickLine={false} axisLine={false}
          tick={{ fill: "var(--foreground)", width: LABEL_WIDTH }} tickFormatter={(name: string) => (name.length > 22 ? `${name.slice(0, 21)}…` : name)}
        />
        <ChartTooltip cursor={{ fill: "var(--muted)" }} content={
          <ChartTooltipContent
            formatter={(v, name, item) => {
              const [below, above] = item.payload[name === "main" ? "mainRange" : "otherRange"] ?? [NaN, NaN];

              return <span className="flex w-full justify-between gap-4"><span className="text-muted-foreground">{name === "main" ? main.label : other?.label}</span><span className="tabular-nums"><Estimate value={Number(v)} low={Number(v) - below} high={Number(v) + above} decimals={4} /></span></span>;
            }}
          />
        } />
        {lowest < 0 && <ReferenceLine x={0} stroke="var(--muted-foreground)" />}
        <Bar dataKey="main" stackId="main" fill="var(--color-main)" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {main.low && <ErrorBar dataKey="mainRange" {...line} />}
        </Bar>
        <Bar dataKey="room" stackId="main" fill="none" isAnimationActive={false} legendType="none" tooltipType="none">
          <LabelList dataKey="main" position="right" className="fill-foreground tabular-nums" formatter={(v) => numberText(Number(v))} />
        </Bar>
        {other && (
          <Bar dataKey="other" fill="var(--color-other)" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {other.low && <ErrorBar dataKey="otherRange" {...line} />}
          </Bar>
        )}
        {other && <ChartLegend verticalAlign="top" align="left" content={<ChartLegendContent className="justify-start pt-0 pb-4" />} />}
      </BarChart>
    </ChartContainer>
  );
}
