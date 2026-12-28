/** The left side: the table, how it was read, and what is wrong with it. */

import { useState } from "react";
import { Download, Info, Settings2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Popover, PopoverContent, PopoverDescription, PopoverHeader, PopoverTitle, PopoverTrigger } from "@/components/ui/popover";
import type { DecimalMark, Role } from "@/tables/interpret";
import { Pick } from "./Pick";
import { Problems } from "./Problems";
import { RowSampling } from "./RowSampling";
import { RunsGrid, StudyGrid, type RowTarget } from "./StudyGrid";
import { plural } from "./text";
import type { Study } from "./useStudy";

const DECIMALS = [["point", "1.5"], ["comma", "1,5"]] as const satisfies readonly (readonly [DecimalMark, string])[];

/** How the file was read: sheet, header row, decimal mark. */
function ReadingOptions({ study }: { study: Study }) {
  const { raw, table, sheet, view } = study;

  if (!raw || !table || !sheet) return null;
  const headerRows = sheet.rows.slice(0, Math.max(30, (table.headerRow ?? 0) + 1));

  return (
    <Popover>
      <PopoverTrigger render={<Button variant="ghost" size="sm" />}><Settings2 aria-hidden /> Reading options</PopoverTrigger>
      <PopoverContent align="end" className="w-80 gap-4 p-4">
        <PopoverHeader>
          <PopoverTitle>How the table was read</PopoverTitle>
          <PopoverDescription>{[...raw.notes, ...table.notes].join(" ") || "Change this if the columns look wrong."}</PopoverDescription>
        </PopoverHeader>
        <FieldGroup className="gap-4">
          {raw.sheets.length > 1 && (
            <Field>
              <FieldLabel>Sheet</FieldLabel>
              <Pick label="Sheet" className="w-full" value={String(view.sheet)} options={raw.sheets.map((s, i) => [String(i), `${s.name}${s.hidden ? " (hidden)" : ""}`])} onChange={(v) => study.setSheet(Number(v))} />
            </Field>
          )}
          <Field>
            <FieldLabel>Column names are in row</FieldLabel>
            <Pick
              label="Column names are in row" className="w-full" value={String(table.headerRow ?? "none")}
              options={[["none", "No row"], ...headerRows.map((_, i): [string, string] => [String(i), String(i + 1)])]}
              onChange={(v) => study.setHeaderRow(v === "none" ? null : Number(v))}
            />
          </Field>
          {raw.format === "text" && (
            <Field>
              <FieldLabel>Decimals look like</FieldLabel>
              <Pick label="Decimals look like" className="w-full" value={table.decimalMark} options={DECIMALS} onChange={study.setDecimalMark} />
            </Field>
          )}
        </FieldGroup>
      </PopoverContent>
    </Popover>
  );
}

function Notes({ notes }: { notes: string[] }) {
  return notes.length === 0 ? null : (
    <Popover>
      <PopoverTrigger render={<Button variant="ghost" size="sm" className="text-output-text" />}><Info aria-hidden /> {plural(notes.length, "note")}</PopoverTrigger>
      <PopoverContent align="end" className="max-h-96 w-96 gap-3 overflow-y-auto p-4">
        <PopoverTitle>Good to know about this table</PopoverTitle>
        {notes.slice(0, 50).map((n) => <p key={n}>{n}</p>)}
      </PopoverContent>
    </Popover>
  );
}

export function TablePane({ study }: { study: Study }) {
  const [target, setTarget] = useState<RowTarget | null>(null);
  const { raw, recipe, design, table } = study;
  const sizeText = (inputs: number, outputs: number) => `${plural(inputs, "input")}, ${plural(outputs, "output")}`;
  const count = (r: Role) => [...study.roles.values()].filter((x) => x === r).length;

  return (
    <section aria-label="Table" data-tour="table" className="flex h-full flex-col">
      <div className="flex h-12 shrink-0 items-center gap-2 border-b bg-card px-4 text-sm whitespace-nowrap">
        <div className="flex min-w-0 flex-col items-start">
          <div className="flex max-w-full items-baseline gap-2">
            <h2 className="font-medium">{raw ? "Your table" : "Sampling design"}</h2>
            <span className="min-w-0 truncate text-muted-foreground">
              {raw && table && !recipe && `${plural(table.dataRows.length, "row")}, ${sizeText(count("input"), count("output"))}`}
              {recipe && sizeText(recipe.problem.names.length, recipe.outputs.length)}
            </span>
          </div>
          <RowSampling study={study} />
        </div>
        <span className="ml-auto flex items-center gap-1">
          <Notes notes={study.notes} />
          <ReadingOptions study={study} />
          {raw && recipe && <Button variant="ghost" size="sm" onClick={study.emptyRuns}><Download aria-hidden /> Empty design</Button>}
        </span>
      </div>
      <Problems study={study} onShowRow={(row) => setTarget({ row })} />
      <div className="min-h-0 flex-1">
        {raw ? <StudyGrid study={study} target={target} /> : design && recipe && <RunsGrid design={design} outputs={recipe.outputs} />}
      </div>
    </section>
  );
}
