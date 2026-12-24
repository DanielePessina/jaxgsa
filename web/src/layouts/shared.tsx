/** Pieces that the layout drafts share. Everything visible is a library component. */

import { useEffect, useMemo, useRef } from "react";
import { ChevronDown, FileSpreadsheet, FolderOpen, Moon, Settings2, Sun, TableProperties } from "lucide-react";
import { DataGrid, type Column, type ColumnOrColumnGroup } from "react-data-grid";
import "react-data-grid/lib/styles.css";
import { Bar, BarChart, LabelList, XAxis, YAxis } from "recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Field, FieldDescription, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverDescription, PopoverHeader, PopoverTitle, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import type { AnalysisResult, ResultSlice } from "@/site/model";
import { yColumnLabel } from "@/site/model";
import { exampleTable } from "@/studio/examples";
import { factsOf } from "@/studio/methodFacts";
import { rankOrder } from "@/studio/RankChart";
import { plural, short } from "@/studio/ui";
import { useStudy, type Study } from "@/studio/useStudy";
import { createWorkerEngine } from "@/studio/workerEngine";
import { cellText, isNumber } from "@/tables/cells";
import { readNumber, type Role, type TableColumn } from "@/tables/interpret";

const engine = createWorkerEngine();

/** The study with the example table open and computed. */
export function useExample(): Study {
  const study = useStudy(engine);
  const opened = useRef(false);
  const ran = useRef(false);

  useEffect(() => {
    if (opened.current) return;
    opened.current = true;
    const clean = exampleTable().split("\r\n").filter((l) => !/,,|n\/a/.test(l)).join("\r\n");
    void study.open(new File([clean], "reactor-example.csv"));
  });

  useEffect(() => {
    if (ran.current || !study.ready) return;
    ran.current = true;
    void study.run();
  });

  return study;
}

export const ROLE_NAME = { input: "Input", output: "Output", ignore: "Ignored" } satisfies Record<Role, string>;

const DOT = { input: "bg-primary", output: "bg-output", ignore: "bg-muted-foreground/40" } satisfies Record<Role, string>;

export function RoleDot({ role }: { role: Role }) {
  return <span aria-hidden className={`size-2 shrink-0 rounded-full ${DOT[role]}`} />;
}

/** A library select that takes its options as a list of [value, label]. */
export function Pick({ label, value, options, onChange, className }: {
  label: string; value: string; options: [string, string][]; onChange: (v: string) => void; className?: string;
}) {
  return (
    <Select items={options.map(([v, l]) => ({ value: v, label: l }))} value={value} onValueChange={(v) => v !== null && onChange(v)}>
      <SelectTrigger aria-label={label} className={className}><SelectValue /></SelectTrigger>
      <SelectContent>
        {options.map(([v, l]) => <SelectItem key={v} value={v}>{l}</SelectItem>)}
      </SelectContent>
    </Select>
  );
}

const BINS = 16;

export function Histogram({ study, column, className = "" }: { study: Study; column: TableColumn; className?: string }) {
  const { sheet, table } = study;

  const bins = useMemo(() => {
    const out = Array.from({ length: BINS }, () => 0);
    const span = column.max - column.min;

    if (!sheet || !table || !(span > 0)) return out;

    for (const r of table.dataRows) {
      const v = readNumber(sheet.rows[r][column.index], table.decimalMark);

      if (isNumber(v)) out[Math.min(BINS - 1, Math.floor((BINS * (v - column.min)) / span))]++;
    }

    return out;
  }, [sheet, table, column]);

  const top = Math.max(...bins, 1);

  return (
    <div aria-hidden className={`flex items-end gap-px ${className}`}>
      {bins.map((n, i) => <span key={i} className="flex-1 rounded-t-[1px] bg-current" style={{ height: `${(100 * n) / top}%` }} />)}
    </div>
  );
}

/** Everything about one column. It opens from the column's header. */
export function ColumnSettings({ study, column }: { study: Study; column: TableColumn }) {
  const role = study.roles.get(column.index) ?? "ignore";
  const range = study.inputRanges.find((r) => r.index === column.index);

  return (
    <>
      <PopoverHeader>
        <PopoverTitle>{column.name}</PopoverTitle>
        <PopoverDescription>
          Column {column.letter}{column.kind === "number" ? `, ${short(column.min)} to ${short(column.max)} in your table` : ", not numbers"}
        </PopoverDescription>
      </PopoverHeader>
      {column.kind === "number" && (
        <Histogram study={study} column={column} className={`h-12 ${role === "output" ? "text-output" : "text-chart-1"}`} />
      )}
      <FieldGroup>
        <Field>
          <FieldLabel>Use this column as</FieldLabel>
          <Pick
            label={`Use of ${column.name}`} value={role} className="w-full"
            options={[["input", "Input"], ["output", "Output"], ["ignore", "Ignored"]]}
            onChange={(v) => study.setRole(column.index, v === "input" ? "input" : v === "output" ? "output" : "ignore")}
          />
        </Field>
        {range && (
          <>
            <Field>
              <FieldLabel>Distribution</FieldLabel>
              <Pick
                label={`Distribution of ${column.name}`} value={range.range.dist} className="w-full"
                options={[["uniform", "Uniform between two values"], ["gaussian", "Normal"]]}
                onChange={(v) => study.setRange(column.name, { ...range.range, dist: v === "gaussian" ? "gaussian" : "uniform" })}
              />
            </Field>
            <div className="grid grid-cols-2 gap-4">
              <Field>
                <FieldLabel htmlFor={`low-${column.index}`}>Lowest</FieldLabel>
                <Input id={`low-${column.index}`} inputMode="decimal" value={range.range.low} onChange={(e) => study.setRange(column.name, { ...range.range, low: e.target.value })} />
              </Field>
              <Field>
                <FieldLabel htmlFor={`high-${column.index}`}>Highest</FieldLabel>
                <Input id={`high-${column.index}`} inputMode="decimal" value={range.range.high} onChange={(e) => study.setRange(column.name, { ...range.range, high: e.target.value })} />
              </Field>
            </div>
            <FieldDescription>{range.guessed ? "Taken from your table. Change it if this input can go further." : "Set by you."}</FieldDescription>
          </>
        )}
      </FieldGroup>
    </>
  );
}

interface Row { at: number }

function HeaderCell({ study, column }: { study: Study; column: TableColumn }) {
  const role = study.roles.get(column.index) ?? "ignore";
  const range = study.inputRanges.find((r) => r.index === column.index);
  const [low, high] = range ? [Number(range.range.low), Number(range.range.high)] : [column.min, column.max];

  return (
    <Popover>
      <PopoverTrigger
        render={<button type="button" />}
        className="-mx-3 flex h-full w-[calc(100%+1.5rem)] cursor-pointer items-center gap-1 px-3 text-left outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
      >
        <span className="min-w-0 flex-1 leading-5">
          <span className="block truncate font-medium">{column.name}</span>
          <span className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground">
            <RoleDot role={role} />
            <span className="truncate">{column.kind === "number" ? `${short(low)} to ${short(high)}` : "Text"}</span>
          </span>
        </span>
        <ChevronDown aria-hidden className="size-3.5 shrink-0 text-muted-foreground" />
      </PopoverTrigger>
      <PopoverContent align="start" className="w-80 gap-4 p-4"><ColumnSettings study={study} column={column} /></PopoverContent>
    </Popover>
  );
}

const GROUPS: [Role, string][] = [["input", "Inputs"], ["output", "Outputs"], ["ignore", "Ignored"]];

export function StudyGrid({ study }: { study: Study }) {
  const { sheet, table, roles } = study;

  const columns = useMemo((): ColumnOrColumnGroup<Row>[] => {
    if (!sheet || !table) return [];
    const role = (c: TableColumn) => roles.get(c.index) ?? "ignore";
    const last = GROUPS.flatMap(([r]) => table.columns.filter((c) => role(c) === r)).at(-1);

    const column = (c: TableColumn): Column<Row> => ({
      key: String(c.index), name: c.name, resizable: true, width: c === last ? "minmax(max-content, 1fr)" : "max-content", minWidth: 104,
      cellClass: `${c.kind === "number" ? "text-right tabular-nums" : ""} ${role(c) === "ignore" ? "text-muted-foreground" : ""}`,
      renderHeaderCell: () => <HeaderCell study={study} column={c} />,
      renderCell: ({ row }) => cellText(sheet.rows[row.at][c.index]),
    });

    return [
      {
        key: "row", name: "Row", width: 56, frozen: true,
        headerCellClass: "text-muted-foreground font-normal!", cellClass: "bg-muted! text-right text-muted-foreground tabular-nums",
        renderCell: ({ row }) => row.at + 1,
      },
      ...GROUPS.flatMap(([r, name]) => {
        const children = table.columns.filter((c) => role(c) === r).map(column);

        return children.length > 0 ? [{ name, children, headerCellClass: "text-muted-foreground font-normal!" }] : [];
      }),
    ];
  }, [study, sheet, table, roles]);

  const rows = useMemo(() => (table?.dataRows ?? []).map((at) => ({ at })), [table]);

  return <DataGrid aria-label="Your table" className="studio-grid" columns={columns} rows={rows} rowHeight={32} headerRowHeight={48} />;
}

/** The inputs ranked by one method, as a library chart. */
export function EffectChart({ result, slice, className = "" }: { result: AnalysisResult; slice: ResultSlice; className?: string }) {
  const facts = factsOf(result.method);
  const main = slice.columns.find((c) => c.key === facts?.main) ?? slice.columns[0];
  const other = slice.columns.find((c) => c.key === "S1" && c !== main);
  const data = rankOrder(main.values).map((i) => ({ name: result.parameters[i], main: main.values[i], other: other?.values[i] }));
  const widest = Math.max(...result.parameters.map((p) => p.length));

  return (
    <ChartContainer
      className={`aspect-auto w-full ${className}`}
      config={{ main: { label: main.label, color: "var(--chart-1)" }, other: { label: other?.label, color: "var(--chart-2)" } }}
    >
      <BarChart data={data} layout="vertical" margin={{ left: 0, right: 48, top: 0, bottom: 0 }} barGap={2} barCategoryGap="24%" accessibilityLayer>
        <XAxis type="number" hide domain={[0, "dataMax"]} />
        <YAxis type="category" dataKey="name" width={Math.min(200, 12 + widest * 7)} tickLine={false} axisLine={false} tick={{ fill: "var(--foreground)", width: 200 }} />
        <ChartTooltip cursor={{ fill: "var(--muted)" }} content={<ChartTooltipContent indicator="line" />} />
        <Bar dataKey="main" fill="var(--color-main)" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          <LabelList dataKey="main" position="right" className="fill-foreground tabular-nums" formatter={(v) => Number(v).toFixed(2)} />
        </Bar>
        {other && <Bar dataKey="other" fill="var(--color-other)" radius={[0, 4, 4, 0]} isAnimationActive={false} />}
        {other && <ChartLegend verticalAlign="top" align="left" content={<ChartLegendContent className="justify-start pt-0 pb-4" />} />}
      </BarChart>
    </ChartContainer>
  );
}

export const outputOptions = (result: AnalysisResult | undefined): [string, string][] =>
  (result?.slices ?? []).map((s, i) => [String(i), yColumnLabel(s.output, s.time)]);

export function fitText(slice: ResultSlice): string | null {
  if (!slice.fit) return null;

  return `The fitted polynomial explains ${(Math.floor(1000 * slice.fit.explainedVariance) / 10).toFixed(1)}% of the variation in this output.`;
}

export function counts(study: Study): string {
  const n = (r: Role) => [...study.roles.values()].filter((x) => x === r).length;

  return `${plural(study.rowsUsed, "row")}, ${plural(n("input"), "input")}, ${plural(n("output"), "output")}`;
}

export function TopBar({ study }: { study: Study }) {
  const dark = document.documentElement.classList.contains("dark");

  return (
    <header className="flex h-14 shrink-0 items-center gap-4 border-b bg-card px-4">
      <span className="font-semibold">jaxgsa <span className="font-normal text-muted-foreground">studio</span></span>
      <Separator orientation="vertical" className="my-4" />
      <span className="flex min-w-0 items-center gap-2 text-sm">
        <FileSpreadsheet aria-hidden className="size-4 shrink-0 text-muted-foreground" />
        <span className="truncate font-medium">{study.raw?.source}</span>
        <Badge variant="secondary">Example</Badge>
      </span>
      <span className="ml-auto flex items-center gap-2">
        <Button variant="outline"><TableProperties aria-hidden /> Make a run table</Button>
        <Button><FolderOpen aria-hidden /> Open your file</Button>
        <Button variant="ghost" size="icon" aria-label="Change theme">{dark ? <Sun aria-hidden /> : <Moon aria-hidden />}</Button>
      </span>
    </header>
  );
}

export function TableBar({ study }: { study: Study }) {
  return (
    <div className="flex h-12 shrink-0 items-center gap-2 border-b bg-card px-4 text-sm">
      <span className="font-medium">Your table</span>
      <span className="text-muted-foreground">{counts(study)}</span>
      <Button variant="ghost" size="sm" className="ml-auto"><Settings2 aria-hidden /> Reading options</Button>
    </div>
  );
}
