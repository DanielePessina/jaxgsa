/** C: one line per input. Its range and its effect stand side by side. The rows are in the second tab. */

import { useState } from "react";
import { Download, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { factsOf } from "@/studio/methodFacts";
import type { Study } from "@/studio/useStudy";
import { counts, fitText, Histogram, outputOptions, Pick, RoleDot, StudyGrid, TopBar } from "./shared";

function Meter({ value, top }: { value: number; top: number }) {
  return (
    <span className="flex items-center gap-3">
      <span className="h-2 flex-1 overflow-hidden rounded-full bg-muted">
        <span className="block h-full rounded-full bg-chart-1" style={{ width: `${Math.max(0, (100 * value) / top)}%` }} />
      </span>
      <span className="w-9 text-right tabular-nums">{value.toFixed(2)}</span>
    </span>
  );
}

export function LayoutC({ study }: { study: Study }) {
  const [output, setOutput] = useState("0");

  const effects = study.results.flatMap((r) => {
    const facts = factsOf(r.method);
    const column = r.slices[Number(output)]?.columns.find((c) => c.key === facts?.main);

    return facts && column ? [{ key: r.method, title: facts.title, label: column.label, values: column.values }] : [];
  });

  const first = study.results[0]?.slices[Number(output)];
  const rows = study.inputRanges.map((r, i) => ({ ...r, i })).sort((a, b) => (effects[0]?.values[b.i] ?? 0) - (effects[0]?.values[a.i] ?? 0));

  return (
    <div className="flex h-dvh flex-col">
      <TopBar study={study} />
      <Tabs defaultValue="inputs" className="min-h-0 flex-1 gap-0">
        <div className="flex h-14 shrink-0 items-center gap-4 border-b px-4">
          <TabsList>
            <TabsTrigger value="inputs" className="px-3">Inputs and results</TabsTrigger>
            <TabsTrigger value="rows" className="px-3">Rows</TabsTrigger>
          </TabsList>
          <span className="text-sm text-muted-foreground">{counts(study)}</span>
          <span className="ml-auto flex gap-2">
            <Button variant="ghost"><SlidersHorizontal aria-hidden /> Settings</Button>
            <Button variant="outline"><Download aria-hidden /> Export</Button>
          </span>
        </div>
        <TabsContent value="inputs" className="min-h-0 overflow-y-auto p-4">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-3">
                What moves
                <Pick label="Output" value={output} options={outputOptions(study.results[0])} onChange={setOutput} />
              </CardTitle>
              <CardDescription>Sorted by the first method. The bars compare the inputs within one method.</CardDescription>
            </CardHeader>
            <CardContent>
              <Table className="**:data-[slot=table-cell]:first:pl-0 **:data-[slot=table-cell]:last:pr-0 **:data-[slot=table-head]:first:pl-0 **:data-[slot=table-head]:last:pr-0">
                <TableHeader>
                  <TableRow>
                    <TableHead>Input</TableHead>
                    <TableHead>In your table</TableHead>
                    <TableHead>Distribution</TableHead>
                    <TableHead>Lowest</TableHead>
                    <TableHead>Highest</TableHead>
                    {effects.map((e) => <TableHead key={e.key} className="w-44">{e.title} <span className="font-normal text-muted-foreground">{e.label.toLowerCase() === e.key ? "" : e.label}</span></TableHead>)}
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rows.map((r) => {
                    const column = study.table?.columns.find((c) => c.index === r.index);

                    return (
                      <TableRow key={r.name} className="h-14">
                        <TableCell className="font-medium"><span className="flex items-center gap-2"><RoleDot role="input" />{r.name}</span></TableCell>
                        <TableCell>{column && <Histogram study={study} column={column} className="h-8 w-28 text-chart-1" />}</TableCell>
                        <TableCell>
                          <Pick label={`Distribution of ${r.name}`} value={r.range.dist} options={[["uniform", "Uniform"], ["gaussian", "Normal"]]} onChange={(v) => study.setRange(r.name, { ...r.range, dist: v === "gaussian" ? "gaussian" : "uniform" })} />
                        </TableCell>
                        <TableCell><Input aria-label={`Lowest value of ${r.name}`} className="w-20 tabular-nums" value={r.range.low} onChange={(e) => study.setRange(r.name, { ...r.range, low: e.target.value })} /></TableCell>
                        <TableCell><Input aria-label={`Highest value of ${r.name}`} className="w-20 tabular-nums" value={r.range.high} onChange={(e) => study.setRange(r.name, { ...r.range, high: e.target.value })} /></TableCell>
                        {effects.map((e) => <TableCell key={e.key}><Meter value={e.values[r.i]} top={Math.max(...e.values)} /></TableCell>)}
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
          <div className="mt-4 grid grid-cols-4 gap-4">
            {effects.map((e) => (
              <Card key={e.key} size="sm">
                <CardHeader>
                  <CardTitle>{e.title}</CardTitle>
                  <CardDescription>{factsOf(e.key)?.measures} {e.key === "pce" && first ? fitText(first) : ""}</CardDescription>
                </CardHeader>
              </Card>
            ))}
          </div>
        </TabsContent>
        <TabsContent value="rows" className="min-h-0"><StudyGrid study={study} /></TabsContent>
      </Tabs>
    </div>
  );
}
