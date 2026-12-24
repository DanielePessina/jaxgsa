/** B: the answer on top, one chart per output. The table below has the full width. */

import { useState } from "react";
import { Download, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { yColumnLabel } from "@/site/model";
import { factsOf } from "@/studio/methodFacts";
import type { Study } from "@/studio/useStudy";
import { EffectChart, fitText, StudyGrid, TableBar, TopBar } from "./shared";

export function LayoutB({ study }: { study: Study }) {
  const [method, setMethod] = useState("pce");
  const result = study.results.find((r) => r.method === method) ?? study.results[0];

  return (
    <div className="flex h-dvh flex-col">
      <TopBar study={study} />
      <ResizablePanelGroup orientation="vertical" className="min-h-0 flex-1">
        <ResizablePanel defaultSize="48%" minSize="25%">
          {result && (
            <div className="flex h-full flex-col gap-4 p-4">
              <div className="flex items-center gap-4">
                <h2 className="text-base font-medium">What moves each output</h2>
                <Tabs value={result.method} onValueChange={(v) => setMethod(String(v))}>
                  <TabsList>
                    {study.results.map((r) => <TabsTrigger key={r.method} value={r.method} className="px-3">{factsOf(r.method)?.title}</TabsTrigger>)}
                  </TabsList>
                </Tabs>
                <span className="ml-auto flex gap-2">
                  <Button variant="ghost"><SlidersHorizontal aria-hidden /> Settings</Button>
                  <Button variant="outline"><Download aria-hidden /> Export</Button>
                </span>
              </div>
              <div className="grid min-h-0 flex-1 grid-cols-2 gap-4">
                {result.slices.slice(0, 2).map((s) => (
                  <Card key={yColumnLabel(s.output, s.time)}>
                    <CardHeader>
                      <CardTitle>{yColumnLabel(s.output, s.time)}</CardTitle>
                      <CardDescription>{fitText(s) ?? factsOf(result.method)?.measures}</CardDescription>
                    </CardHeader>
                    <CardContent className="min-h-0 flex-1"><EffectChart result={result} slice={s} className="h-full" /></CardContent>
                  </Card>
                ))}
              </div>
            </div>
          )}
        </ResizablePanel>
        <ResizableHandle withHandle />
        <ResizablePanel defaultSize="52%" minSize="25%" className="flex flex-col">
          <TableBar study={study} />
          <div className="min-h-0 flex-1"><StudyGrid study={study} /></div>
        </ResizablePanel>
      </ResizablePanelGroup>
    </div>
  );
}
