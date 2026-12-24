/** A: the table on the left, the answer beside it. Both always in view. */

import { useState } from "react";
import { Download, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Separator } from "@/components/ui/separator";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { factsOf } from "@/studio/methodFacts";
import { rankOrder } from "@/studio/RankChart";
import type { Study } from "@/studio/useStudy";
import { EffectChart, fitText, outputOptions, Pick, StudyGrid, TableBar, TopBar } from "./shared";

export function LayoutA({ study }: { study: Study }) {
  const [method, setMethod] = useState("pce");
  const [output, setOutput] = useState("0");
  const result = study.results.find((r) => r.method === method) ?? study.results[0];
  const slice = result?.slices[Number(output)];

  return (
    <div className="flex h-dvh flex-col">
      <TopBar study={study} />
      <ResizablePanelGroup orientation="horizontal" className="min-h-0 flex-1">
        <ResizablePanel defaultSize="67%" minSize="35%" className="flex flex-col">
          <TableBar study={study} />
          <div className="min-h-0 flex-1"><StudyGrid study={study} /></div>
        </ResizablePanel>
        <ResizableHandle withHandle />
        <ResizablePanel defaultSize="33%" minSize="26%" className="flex flex-col bg-card">
          <div className="flex h-12 shrink-0 items-center gap-2 border-b px-4 text-sm">
            <span className="font-medium">Results</span>
            <Button variant="ghost" size="sm" className="ml-auto"><SlidersHorizontal aria-hidden /> Settings</Button>
            <Button variant="outline" size="sm"><Download aria-hidden /> Export</Button>
          </div>
          {result && slice && (
            <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4">
              <Tabs value={result.method} onValueChange={(v) => setMethod(String(v))}>
                <TabsList className="w-full">
                  {study.results.map((r) => <TabsTrigger key={r.method} value={r.method}>{factsOf(r.method)?.title}</TabsTrigger>)}
                </TabsList>
              </Tabs>
              <div className="flex items-center justify-between gap-4">
                <h2 className="text-base font-medium">What moves the output</h2>
                <Pick label="Output" value={output} options={outputOptions(result)} onChange={setOutput} />
              </div>
              <EffectChart result={result} slice={slice} className="h-56 shrink-0" />
              <p className="text-sm text-muted-foreground">{factsOf(result.method)?.measures} {fitText(slice)}</p>
              <Separator />
              <Table className="**:data-[slot=table-cell]:first:pl-0 **:data-[slot=table-cell]:last:pr-0 **:data-[slot=table-head]:first:pl-0 **:data-[slot=table-head]:last:pr-0">
                <TableHeader>
                  <TableRow>
                    <TableHead>Input</TableHead>
                    {slice.columns.map((c) => <TableHead key={c.key} className="text-right">{c.label}</TableHead>)}
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rankOrder(slice.columns[slice.columns.length - 1].values).map((i) => (
                    <TableRow key={i}>
                      <TableCell>{result.parameters[i]}</TableCell>
                      {slice.columns.map((c) => <TableCell key={c.key} className="text-right tabular-nums">{c.values[i].toFixed(4)}</TableCell>)}
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
        </ResizablePanel>
      </ResizablePanelGroup>
    </div>
  );
}
