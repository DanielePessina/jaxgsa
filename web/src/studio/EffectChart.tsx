/** The inputs ranked by one method, as a library chart. */

import { Bar, BarChart, LabelList, ReferenceLine, XAxis, YAxis } from "recharts";
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import type { AnalysisResult, ResultSlice } from "@/site/model";
import { factsOf } from "./methodFacts";
import { CHART_ROWS, rankOrder } from "./ranking";
import { indexText } from "./text";

const LABEL_WIDTH = 160;

export default function EffectChart({ result, slice }: { result: AnalysisResult; slice: ResultSlice }) {
  const main = slice.columns.find((c) => c.key === factsOf(result.method)?.main) ?? slice.columns[0];
  const other = slice.columns.find((c) => c.key === "S1" && c !== main);
  const value = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? v : null);
  const data = rankOrder(main.values).slice(0, CHART_ROWS).map((i) => ({ name: result.parameters[i], main: value(main.values[i]), other: value(other?.values[i]) }));
  const widest = Math.max(...data.map((d) => d.name.length));
  const lowest = Math.min(0, ...data.flatMap((d) => [d.main ?? 0, d.other ?? 0]));

  return (
    <ChartContainer
      className="aspect-auto w-full shrink-0"
      style={{ height: data.length * (other ? 40 : 32) + (other ? 40 : 8) }}
      config={{ main: { label: main.label, color: "var(--chart-1)" }, other: { label: other?.label, color: "var(--chart-2)" } }}
    >
      <BarChart data={data} layout="vertical" margin={{ left: 0, right: 52, top: 0, bottom: 0 }} barGap={2} barCategoryGap="22%" accessibilityLayer>
        <XAxis type="number" hide domain={[lowest, "dataMax"]} />
        <YAxis
          type="category" dataKey="name" width={Math.min(LABEL_WIDTH, 12 + widest * 7)} interval={0} tickLine={false} axisLine={false}
          tick={{ fill: "var(--foreground)", width: LABEL_WIDTH }} tickFormatter={(name: string) => (name.length > 22 ? `${name.slice(0, 21)}…` : name)}
        />
        <ChartTooltip cursor={{ fill: "var(--muted)" }} content={<ChartTooltipContent indicator="line" />} />
        {lowest < 0 && <ReferenceLine x={0} stroke="var(--muted-foreground)" />}
        <Bar dataKey="main" fill="var(--color-main)" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          <LabelList dataKey="main" position="right" className="fill-foreground tabular-nums" formatter={(v) => indexText(Number(v), 2)} />
        </Bar>
        {other && <Bar dataKey="other" fill="var(--color-other)" radius={[0, 4, 4, 0]} isAnimationActive={false} />}
        {other && <ChartLegend verticalAlign="top" align="left" content={<ChartLegendContent className="justify-start pt-0 pb-4" />} />}
      </BarChart>
    </ChartContainer>
  );
}
