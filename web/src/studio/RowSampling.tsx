/** How the studio takes the rows: at random, or as a design for one method. It decides which methods can use them. */

import { ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTitle, PopoverTrigger } from "@/components/ui/popover";
import { Choice } from "./Choice";
import { designName } from "./methodFacts";
import { plural } from "./text";
import type { Sampling, Study } from "./useStudy";

const OPTIONS = [
  ["random", "Random sample", "Monte Carlo, Latin hypercube, Sobol sequence or past runs."],
  ["elsewhere", "A design for one method, made elsewhere", "Sobol (Saltelli), Morris, Kucherenko or eFAST. The studio does not know the order of its rows, so no method can use them."],
] as const satisfies readonly (readonly [Sampling, string, string])[];

/** What the studio saw in the rows, when they look like a design. */
export const patternText = ({ pattern }: Study): string =>
  pattern ? `Only one input changes in ${pattern.steps.toLocaleString("en")} of ${plural(pattern.rows, "row")}. Sobol (Saltelli) and Morris designs have this pattern.` : "";

const LINE = "max-w-full truncate text-xs text-muted-foreground";

/** Always in the header of the table. A table that the studio planned has nothing to change. */
export function RowSampling({ study }: { study: Study }) {
  const { recipe, design, elsewhere, pattern } = study;

  if (recipe) return <span className={`${LINE} leading-5`}>Rows: {designName(recipe.method)}{design && `, ${plural(design.nRuns, "run")}`}</span>;

  return (
    <Popover>
      <PopoverTrigger render={<Button variant="ghost" size="xs" className={`-mx-[5px] h-5 gap-0.5 px-1 font-normal ${LINE} ${elsewhere ? "text-output-text" : ""}`} />}>
        Rows: {elsewhere ? "design made elsewhere" : "random sample"} <ChevronDown aria-hidden />
      </PopoverTrigger>
      <PopoverContent align="start" className="w-96 gap-3 p-4">
        <PopoverTitle>How the rows were sampled</PopoverTitle>
        <div role="radiogroup" aria-label="How the rows were sampled" className="grid gap-2">
          {OPTIONS.map(([key, title, about]) => (
            <Choice key={key} name="sampling" value={key} title={title} checked={(key === "elsewhere") === elsewhere} onChange={() => study.setSampling(key)}>{about}</Choice>
          ))}
        </div>
        {pattern && <p className="text-muted-foreground">{patternText(study)}</p>}
      </PopoverContent>
    </Popover>
  );
}
