/** What the loaded example is. The panel covers the table only, so the results stay visible. */

import { useEffect, useRef, type ReactNode } from "react";
import { Dialog as DialogPrimitive } from "@base-ui/react/dialog";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { DialogClose, DialogDescription, DialogPortal, DialogTitle } from "@/components/ui/dialog";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { ProblemRow } from "@/site/problemRows";
import { EXAMPLE_TEXT, type ExampleText } from "./exampleText";
import { TABLE_SIDE } from "./ExampleInfo";
import type { Example } from "./examples";
import { METHOD_FACTS } from "./methodFacts";
import { NumberView } from "./Numbers";
import { sliceOf } from "./useAnalyses";
import type { Study } from "./useStudy";

const QUIET = "text-muted-foreground";

const CELL = "whitespace-normal align-top";

const LINK = "text-link underline underline-offset-4";

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-2">
      <h3 className="font-medium">{title}</h3>
      {children}
    </section>
  );
}

/** "x1" with its number lowered. */
function Symbol({ of }: { of: string }) {
  const [, letters, index] = /^(\D+)(\d*)$/.exec(of) ?? ["", of, ""];

  return <>{letters === "pH" ? letters : <i>{letters}</i>}{index && <sub>{index}</sub>}</>;
}

const rangeText = (row: ProblemRow) => {
  if (row.dist === "gaussian") return `normal, mean ${row.mean}, variance ${row.variance}`;
  // The ranges of the Ishigami function are plus and minus pi.
  const end = (text: string) => (Math.abs(Number(text)) === Math.PI ? `${text.startsWith("-") ? "-" : ""}π` : text).replace("-", "\u2212");

  return `${end(row.low)} to ${end(row.high)}`;
};

function Inputs({ example, text }: { example: Example; text: ExampleText }) {
  return (
    <Table>
      <TableHeader>
        <TableRow><TableHead>Input</TableHead><TableHead>Meaning</TableHead>{!text.noUnits && <TableHead>Unit</TableHead>}<TableHead>Range</TableHead></TableRow>
      </TableHeader>
      <TableBody>
        {text.inputs.map(({ symbol, meaning, unit }, i) => (
          <TableRow key={symbol}>
            <TableCell className={CELL}><Symbol of={symbol} />{symbol === "τ" && <span className={QUIET}> (tau)</span>}</TableCell>
            <TableCell className={CELL}>{meaning}</TableCell>
            {!text.noUnits && <TableCell className={CELL}>{unit}</TableCell>}
            <TableCell className="align-top whitespace-nowrap tabular-nums">{rangeText(example.inputs[i])}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

/** The exact Sobol indices beside those of the first method on the page that gives both. */
function Exact({ study, example }: { study: Study; example: Example }) {
  if (!example.reference) return null;
  const { S1, ST } = example.reference;

  const found = study.methods.flatMap((m) => {
    const columns = sliceOf(m, study.output?.label)?.columns ?? [];
    const [s1, st] = ["S1", "ST"].map((key) => columns.find((c) => c.key === key)?.values);

    return s1 && st ? [{ title: METHOD_FACTS[m.method].title, s1, st }] : [];
  })[0];

  const number = (v: number | undefined) => <TableCell className="text-right tabular-nums">{v === undefined ? "–" : <NumberView value={v} decimals={3} />}</TableCell>;

  return (
    <Part title="Exact Sobol indices">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Input</TableHead>
            {["S1", "ST"].map((k) => [<TableHead key={k} className="text-right">{k}, exact</TableHead>, <TableHead key={`${k} computed`} className="text-right">{k}, computed</TableHead>])}
          </TableRow>
        </TableHeader>
        <TableBody>
          {example.inputs.map(({ name }, i) => (
            <TableRow key={name}><TableCell><Symbol of={name} /></TableCell>{number(S1[i])}{number(found?.s1[i])}{number(ST[i])}{number(found?.st[i])}</TableRow>
          ))}
        </TableBody>
      </Table>
      <p className={QUIET}>{found ? `The computed values come from ${found.title}, with the rows of the table.` : "The computed values appear here when they are ready."}</p>
    </Part>
  );
}

export default function ExamplePane({ study, example }: { study: Study; example: Example }) {
  const text: ExampleText = EXAMPLE_TEXT[example.id];
  const body = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void body.current?.scrollTo(0, 0);
  }, [example.id]);

  return (
    <DialogPortal container={document.getElementById(TABLE_SIDE)}>
      <DialogPrimitive.Popup initialFocus={body} className="absolute inset-0 flex flex-col bg-popover text-sm text-popover-foreground outline-none">
        <div className="flex h-12 shrink-0 items-center justify-between border-b pr-2 pl-6">
          <DialogTitle>{example.label}</DialogTitle>
          <DialogClose render={<Button variant="ghost" size="icon-sm" aria-label="Close" />}><X aria-hidden /></DialogClose>
        </div>
        <div ref={body} tabIndex={0} role="region" aria-label={`About ${example.label}`} className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto px-6 py-5 leading-6 outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset">
          <DialogDescription className="text-foreground">{text.what}</DialogDescription>
          <Part title="Equation">
            {/* The build made this MathML from our own files. */}
            <div tabIndex={0} role="region" aria-label="Equation" className="equation overflow-x-auto rounded-md bg-muted/50 px-3 py-4 outline-none focus-visible:ring-2 focus-visible:ring-ring" dangerouslySetInnerHTML={{ __html: text.equation }} />
            {text.where.map((line) => <p key={line} className={QUIET}>{line}</p>)}
          </Part>
          <Part title="Inputs">
            <Inputs example={example} text={text} />
            {text.noUnits && <p className={QUIET}>{text.noUnits}</p>}
          </Part>
          <Part title={example.outputs.length === 1 ? "Output" : "Outputs"}>
            <Table>
              <TableHeader><TableRow><TableHead>Name in the table</TableHead><TableHead>What it is</TableHead></TableRow></TableHeader>
              <TableBody>
                {example.outputs.map((name, i) => <TableRow key={name}><TableCell className="align-top whitespace-nowrap">{name}</TableCell><TableCell className={CELL}>{text.outputs[i]}</TableCell></TableRow>)}
              </TableBody>
            </Table>
          </Part>
          <Exact study={study} example={example} />
          <Part title={text.references.length > 1 ? "References" : "Reference"}>
            {text.source && <p>{text.source}</p>}
            {text.references.length > 0 && <ul className="flex flex-col gap-1">{text.references.map((r) => <li key={r.url}><a className={LINK} href={r.url} target="_blank" rel="noreferrer">{r.text}</a></li>)}</ul>}
          </Part>
        </div>
      </DialogPrimitive.Popup>
    </DialogPortal>
  );
}
