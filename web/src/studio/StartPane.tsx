/** The page before there is a table: the three ways to get one. */

import type { ReactNode } from "react";
import { ChevronDown, FlaskConical, CircleHelp, FolderOpen, Route, TableProperties } from "lucide-react";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { EXAMPLES } from "./examples";
import { useHelp } from "./Help";
import { Problems } from "./Problems";
import type { Study } from "./useStudy";

/** The same examples as in the sampling design form. Here they come with their results. */
export function ExampleMenu({ study, quiet }: { study: Study; quiet?: boolean }) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger render={<Button variant={quiet ? "ghost" : "outline"} />}>{!quiet && <FlaskConical aria-hidden />} Load an example <ChevronDown aria-hidden /></DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-96">
        {EXAMPLES.map((e) => (
          <DropdownMenuItem key={e.id} className="flex-col items-start gap-0" onClick={() => study.loadExample(e.id)}>
            <span className="font-medium">{e.label}</span>
            <span className="text-xs text-muted-foreground">{e.about}</span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

const Way = ({ title, children, action }: { title: string; children: ReactNode; action: ReactNode }) => (
  <li className="flex items-center justify-between gap-8 py-5">
    <div>
      <h2 className="font-medium">{title}</h2>
      <p className="mt-1 text-sm text-muted-foreground">{children}</p>
    </div>
    <span className="shrink-0">{action}</span>
  </li>
);

export function StartPane({ study, onOpen, onGenerate, onTour }: { study: Study; onOpen: () => void; onGenerate: () => void; onTour: () => void }) {
  const showHelp = useHelp();

  return (
    <div className="flex h-full flex-col overflow-y-auto">
      <Problems study={study} onShowRow={() => {}} />
      <div className="m-auto w-full max-w-3xl px-6 py-10">
        <h1 className="text-lg font-medium">No table yet</h1>
        <ul className="mt-3 divide-y border-y">
          <Way title="You have inputs and results" action={<Button onClick={onOpen}><FolderOpen aria-hidden /> Open your file</Button>}>
            Excel, CSV, TSV or Parquet, one row per run. Or drop it here, or paste cells.
          </Way>
          <Way title="You want to see how it works" action={<ExampleMenu study={study} />}>
            A table with inputs and outputs. The results appear at once.
          </Way>
          <Way title="You still have to run your model" action={<Button variant="outline" onClick={onGenerate}><TableProperties aria-hidden /> Generate a sampling design</Button>}>
            The studio plans the runs. You fill in the outputs and bring it back.
          </Way>
        </ul>
        <div className="mt-5 flex items-center gap-6 text-sm">
          <Button variant="link" className="h-auto p-0 text-link" onClick={onTour}><Route aria-hidden /> Show me around</Button>
          <Button variant="link" className="h-auto p-0 text-link" onClick={() => showHelp("start")}><CircleHelp aria-hidden /> What the methods measure</Button>
        </div>
      </div>
    </div>
  );
}
