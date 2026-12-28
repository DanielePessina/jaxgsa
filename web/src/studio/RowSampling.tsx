/** How the studio takes the rows: at random, as a design that it checks, or as another design. It decides which methods can use them. */

import { ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTitle, PopoverTrigger } from "@/components/ui/popover";
import { Choice } from "./Choice";
import { designName } from "./methodFacts";
import { plural } from "./text";
import type { ReadDesign, Sampling } from "./useSampling";
import type { Study } from "./useStudy";

const OPTIONS = [
  ["random", "Random sample", "Monte Carlo, Latin hypercube, Sobol sequence or past runs."],
  ["sobol", "Sobol (Saltelli) design", "From jaxgsa, SALib or another program. The studio checks every row. The rows must be complete and in their original order."],
  ["efast", "eFAST design", "Checked in the same way. If an input has a normal distribution, set it first in the header of its column."],
  ["elsewhere", "Another design for one method", "Morris, Kucherenko or others. The studio does not know the order of its rows, so no method can use them."],
] as const satisfies readonly (readonly [Sampling, string, string])[];

/** What the studio saw in the rows, when they look like a design. */
export const patternText = ({ rows: { pattern } }: Study): string =>
  pattern ? `Only one input changes in ${pattern.steps.toLocaleString("en")} of ${plural(pattern.rows, "row")}. Sobol (Saltelli) and Morris designs have this pattern.` : "";

const sizeText = (reading: ReadDesign): string =>
  reading.method === "sobol" ? plural(reading.design.baseN, "base point") : `${reading.design.nPerCurve.toLocaleString("en")} points per curve`;

/** What the studio read from the rows, or why it could not. */
function checkText({ rows: { sampling, reading, refusal }, inputRanges }: Study): string {
  if (refusal) return `Not a complete ${designName(sampling === "efast" ? "efast" : "sobol")}. ${refusal}`;

  if (!reading) return "";

  return `Every row fits ${reading.method === "sobol" ? "a" : "an"} ${designName(reading.method)}: ${sizeText(reading)}, ${plural(inputRanges.length, "input")}${reading.method === "sobol" ? `, ${plural(reading.step, "row")} per base point` : ""}.`;
}

/** How the studio takes the rows, in a few words. */
function rowsName({ sampling, reading, fits }: Study["rows"]): string {
  if (sampling === "random") return "random sample";

  if (sampling === "elsewhere") return "design made elsewhere";

  return fits && reading ? `${designName(sampling)}, ${sizeText(reading)}` : `not a complete ${designName(sampling)}`;
}

const LINE = "max-w-full truncate text-xs text-muted-foreground";

/** Always in the header of the table. A table that the studio planned has nothing to change. */
export function RowSampling({ study }: { study: Study }) {
  const { recipe, design, rows: { sampling, elsewhere, refusal, pattern } } = study;
  const check = checkText(study);

  if (recipe) return <span className={`${LINE} leading-5`}>Rows: {designName(recipe.method)}{design && `, ${plural(design.nRuns, "run")}`}</span>;

  return (
    <Popover>
      <PopoverTrigger render={<Button variant="ghost" size="xs" className={`-mx-[5px] h-5 gap-0.5 px-1 font-normal ${LINE} ${elsewhere ? "text-output-text" : ""}`} />}>
        Rows: {rowsName(study.rows)} <ChevronDown aria-hidden />
      </PopoverTrigger>
      <PopoverContent align="start" className="w-96 gap-3 p-4">
        <PopoverTitle>How the rows were sampled</PopoverTitle>
        <div role="radiogroup" aria-label="How the rows were sampled" className="grid gap-2">
          {OPTIONS.map(([key, title, about]) => (
            <Choice key={key} name="sampling" value={key} title={title} checked={key === sampling} onChange={() => study.setSampling(key)}>{about}</Choice>
          ))}
        </div>
        {pattern && <p className="text-muted-foreground">{patternText(study)}</p>}
        {check && <p className={refusal && sampling !== "elsewhere" ? "text-output-text" : "text-muted-foreground"}>{check}</p>}
      </PopoverContent>
    </Popover>
  );
}
