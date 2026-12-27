/** The user's table, or the empty sampling design of a study. */

import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import { ChevronDown, ChevronsLeftRight, ChevronsRightLeft, CircleAlert } from "lucide-react";
import { DataGrid, type Column, type ColumnOrColumnGroup, type DataGridHandle } from "react-data-grid";
import "react-data-grid/lib/styles.css";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { classifyYColumn, yColumnLabel, type GeneratedDesign } from "@/site/model";
import { cellText, isNumber, type Cell } from "@/tables/cells";
import { readNumber, RUN_ID, type DecimalMark, type Role, type TableColumn } from "@/tables/interpret";
import { ColumnSettings } from "./ColumnSettings";
import { axisText, shortText } from "./numberText";
import { plural, short } from "./text";
import type { Study } from "./useStudy";

const DOT = { input: "bg-role-input", output: "bg-output", ignore: "bg-muted-foreground/40" } satisfies Record<Role, string>;

const GROUPS = [["input", "Inputs"], ["output", "Outputs"], ["ignore", "Ignored"]] as const satisfies readonly (readonly [Role, string])[];

const QUIET = "text-muted-foreground font-normal!";

/** Lets a header follow the study while the columns stay the same objects, so the grid does not measure them again. */
const Shown = createContext<Study | null>(null);

/** Three digits are enough under a name. The settings of the column show the whole number. */
const brief = (v: number | string) => (Number.isFinite(Number(v)) && String(v).trim() !== "" ? shortText(Number(v), 3) : String(v));

/** Two different ends never read the same: a pressure from 101,300 to 101,350 shows all its digits. */
function endsText(low: number | string, high: number | string): string {
  const [from, to] = [brief(low), brief(high)];
  const ends = [Number(low), Number(high)];

  return from === to && ends.every(Number.isFinite) ? ends.map(axisText(ends)).join(" to ") : `${from} to ${to}`;
}

/** The label that the results use for an output column. A column such as y_t10 is y at time 10. */
function labelOf(name: string): string {
  const { output, time } = classifyYColumn(name);

  return yColumnLabel(output, time);
}

/** The second line of a header: the range of an input, or what the column holds. */
function rangeText(study: Study, column: TableColumn): string {
  const range = study.inputRanges.find((r) => r.index === column.index)?.range;

  if (range) return range.dist === "gaussian" ? `Normal, mean ${range.mean || "?"}` : endsText(range.low, range.high);

  if (column.kind === "number") return endsText(column.min, column.max);

  return column.kind === "empty" ? "Empty" : "Text";
}

/** The length of the longer line when a name is cut into two lines at its best space. */
function twoLines(name: string): number {
  const spaces = Array.from(name.matchAll(/ /g), (m) => m.index);

  return Math.min(name.length, ...spaces.map((at) => Math.max(at, name.length - at - 1)));
}

/** Wide enough for the header, so the columns do not depend on the rows in view. */
const columnWidth = (name: string, range = "") => Math.min(280, Math.max(92, 46 + 7.5 * twoLines(name), 48 + 6 * range.length));

const NAME = "line-clamp-2 font-medium leading-4.5 text-balance whitespace-normal";

/** The last column takes the space that is left. */
const widthOf = (width: number, last: boolean) => (last ? `minmax(${width}px, 1fr)` : width);

/** Long numbers are shortened for reading. The calculation uses every digit. */
function shownText(cell: Cell, mark: DecimalMark): string {
  const text = cellText(cell);

  if (text.length <= 10) return text;
  const value = readNumber(cell, mark);

  return isNumber(value) ? String(Number(value.toPrecision(6))).replace(".", mark === "comma" ? "," : ".") : text;
}

function HeaderCell({ column, tabIndex }: { column: TableColumn; tabIndex: number }) {
  const study = useContext(Shown);

  if (!study) return null;
  const role = study.roles.get(column.index) ?? "ignore";
  const range = study.inputRanges.find((r) => r.index === column.index);

  const plotted = (role === "input" && study.input === column.name) || (role === "output" && study.output?.label === labelOf(column.name));
  const click = "cursor-pointer outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset";
  const colour = role === "input" && study.ready ? { background: study.colourOf(column.name) } : undefined;

  const label = (
    <span className="min-w-0 flex-1 leading-5">
      <span className={NAME} title={column.name}>{column.name}</span>
      <span className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground">
        <span aria-hidden className={`size-2 shrink-0 ${role === "input" ? "rounded-xs" : "rounded-full"} ${DOT[role]}`} style={colour} />
        <span className="truncate">{rangeText(study, column)}</span>
      </span>
    </span>
  );

  return (
    <span className={`-mx-2 flex h-full w-[calc(100%+1rem)] ${range?.error ? "bg-destructive/15" : ""}`} style={plotted ? { boxShadow: `inset 0 -3px ${colour?.background ?? "var(--output)"}` } : undefined}>
      {study.ready && role !== "ignore" ? (
        <button
          type="button" tabIndex={tabIndex} aria-pressed={plotted} className={`flex min-w-0 flex-1 items-center pl-2 text-left ${click}`}
          onClick={() => (role === "input" ? study.pickInput(column.name) : study.showOutput(labelOf(column.name)))}
        >
          <span className="sr-only">Plot </span>{label}
        </button>
      ) : <span className="flex min-w-0 flex-1 items-center pl-2">{label}</span>}
      <Popover>
        <PopoverTrigger render={<button type="button" />} tabIndex={tabIndex} aria-label={`Settings of ${column.name}`} data-tour="column" className={`flex w-6 shrink-0 items-center justify-center text-muted-foreground ${click}`}>
          <ChevronDown aria-hidden className="size-3.5" />
        </PopoverTrigger>
        <PopoverContent align="end" className="w-80 gap-4 p-4"><ColumnSettings study={study} column={column} /></PopoverContent>
      </Popover>
    </span>
  );
}

interface Row {
  at: number;
}

const FOLD = "flex cursor-pointer items-center rounded-sm outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring";

/** The name of an open group of columns. A click folds the group. */
const GroupName = ({ role, name, onFold }: { role: Role; name: string; onFold: () => void }) => (
  <button type="button" data-group={role} aria-expanded title={`Hide the ${name.toLowerCase()}`} className={`sticky left-15 h-full gap-1.5 ${FOLD}`} onClick={onFold}>
    {name}<ChevronsRightLeft aria-hidden className="size-3.5 opacity-60" />
  </button>
);

/** A folded group: one narrow column with its name and the number of columns. */
function FoldedName({ role, name, columns, tabIndex, onUnfold }: { role: Role; name: string; columns: TableColumn[]; tabIndex: number; onUnfold: () => void }) {
  const study = useContext(Shown);
  const wrong = study?.inputRanges.some((r) => r.error && columns.some((c) => c.index === r.index));

  return (
    <button type="button" data-group={role} tabIndex={tabIndex} aria-expanded={false} title={`Show the ${name.toLowerCase()}`} className={`h-full w-full flex-col justify-end gap-1.5 pb-2 ${FOLD} ${wrong ? "bg-destructive/15 text-destructive-text" : ""}`} onClick={onUnfold}>
      <span className="whitespace-nowrap [writing-mode:sideways-lr] [@supports_not(writing-mode:sideways-lr)]:rotate-180 [@supports_not(writing-mode:sideways-lr)]:[writing-mode:vertical-rl]">{name} ({columns.length})</span>
      {wrong ? <CircleAlert role="img" aria-label="A range needs a correction" className="size-3.5" /> : <ChevronsLeftRight aria-hidden className="size-3.5 opacity-60" />}
    </button>
  );
}

/** Which groups are folded. The focus follows the button, which changes its place. */
function useFolded(grid: RefObject<DataGridHandle | null>, target: RowTarget | null) {
  const [folded, setFolded] = useState<ReadonlySet<Role>>(new Set());
  const moved = useRef<Role | null>(null);

  const fold = useCallback((role: Role) => {
    moved.current = role;
    setFolded((now) => {
      const next = new Set(now);

      if (!next.delete(role)) next.add(role);

      return next;
    });
  }, []);

  useLayoutEffect(() => {
    if (moved.current) grid.current?.element?.querySelector<HTMLElement>(`[data-group="${moved.current}"]`)?.focus();
    moved.current = null;
  }, [folded, grid]);

  // A row with a problem opens every group, so that the value to correct is in view.
  useEffect(() => {
    if (target) setFolded(new Set());
  }, [target]);

  return { folded, fold };
}

export interface RowTarget {
  row: number;
}

export function StudyGrid({ study, target }: { study: Study; target: RowTarget | null }) {
  const { sheet, table, roles, recipe, rowProblems, view } = study;
  const grid = useRef<DataGridHandle>(null);
  const { folded, fold } = useFolded(grid, target);
  const rows = useMemo(() => (table?.dataRows ?? []).map((at): Row => ({ at })), [table]);

  const columns = useMemo((): ColumnOrColumnGroup<Row>[] => {
    if (!sheet || !table) return [];
    const role = (c: TableColumn) => roles.get(c.index) ?? "ignore";
    const last = GROUPS.flatMap(([r]) => table.columns.filter((c) => role(c) === r)).at(-1);

    const isBad = (c: TableColumn, row: Row) =>
      (role(c) === "output" || (role(c) === "input" && !recipe)) && !isNumber(readNumber(sheet.rows[row.at][c.index], table.decimalMark));

    const column = (c: TableColumn): Column<Row> => ({
        key: String(c.index), name: c.name, resizable: true, width: widthOf(columnWidth(c.name, endsText(c.min, c.max)), c === last), minWidth: 80,
        cellClass: (row) =>
          `c-${c.index} ${c.kind === "number" ? "text-right tabular-nums" : ""} ${role(c) === "ignore" ? "text-muted-foreground" : ""} ${isBad(c, row) ? "bg-destructive/15! text-destructive-text" : ""}`,
        renderHeaderCell: ({ tabIndex }) => <HeaderCell column={c} tabIndex={tabIndex} />,
        renderCell: ({ row }) => {
          const text = shownText(sheet.rows[row.at][c.index], table.decimalMark);

          return isBad(c, row) ? <><CircleAlert aria-hidden className="mr-1.5 inline size-3.5 align-[-2px]" />{text || "blank"}</> : text;
        },
    });

    return [
      {
        key: "row", name: "Row", width: 52, frozen: true, headerCellClass: QUIET,
        cellClass: "bg-muted! text-right text-muted-foreground tabular-nums", renderCell: ({ row }) => row.at + 1,
      },
      ...GROUPS.flatMap(([r, name]): ColumnOrColumnGroup<Row>[] => {
        const own = table.columns.filter((c) => role(c) === r);

        if (own.length === 0) return [];

        if (!folded.has(r)) return [{ name: <GroupName role={r} name={name} onFold={() => fold(r)} />, children: own.map(column), headerCellClass: QUIET }];

        return [{
          key: `folded-${r}`, name, width: 44, minWidth: 44, headerCellClass: `p-0! ${QUIET}`,
          renderHeaderCell: ({ tabIndex }) => <FoldedName role={r} name={name} columns={own} tabIndex={tabIndex} onUnfold={() => fold(r)} />,
          cellClass: (row) => `bg-muted/50 text-center ${own.some((c) => isBad(c, row)) ? "bg-destructive/15! text-destructive-text" : ""}`,
          renderCell: ({ row }) => {
            const bad = own.filter((c) => isBad(c, row));

            return bad.length > 0 && <CircleAlert role="img" aria-label={`${plural(bad.length, "value")} here cannot be used: ${bad.map((c) => c.name).join(", ")}`} className="inline size-3.5 align-[-2px]" />;
          },
        }];
      }),
    ];
  }, [sheet, table, roles, recipe, folded, fold]);

  const out = useMemo(() => new Set(view.leaveOut ? rowProblems.map((p) => p.row) : []), [view.leaveOut, rowProblems]);

  // A click on a problem goes to its row.
  useEffect(() => {
    const rowIdx = target ? rows.findIndex((r) => r.at === target.row) : -1;

    if (rowIdx >= 0) grid.current?.setActivePosition({ rowIdx, idx: 0 }, { shouldFocus: true });
  }, [target, rows]);

  // Another output: bring its column into view. The first one of a table does not move the table.
  const chosen = study.ready ? study.output?.label : undefined;
  const before = useRef(chosen);

  const place = useMemo(() => {
    const order = GROUPS.flatMap(([r]) => {
      const own = (table?.columns ?? []).filter((c) => (roles.get(c.index) ?? "ignore") === r);

      return folded.has(r) ? own.slice(0, 1).map(() => null) : own.map((c) => c.name);
    });

    // The row numbers come first.
    return 1 + order.findIndex((name) => name !== null && labelOf(name) === chosen);
  }, [table, roles, folded, chosen]);

  useEffect(() => {
    const changed = before.current !== undefined && before.current !== chosen;
    before.current = chosen;

    if (changed && place > 0) grid.current?.scrollToCell({ idx: place });
  }, [chosen, place]);

  const marked = table?.columns.find((c) => roles.get(c.index) === "input" && c.name === study.input);

  return (
    <Shown value={study}>
      {/* A rule and not a new class, so that the columns stay the same objects. */}
      {marked && study.ready && <style>{`.studio-grid .c-${marked.index} { background: color-mix(in oklch, ${study.colourOf(marked.name)} 10%, transparent); }`}</style>}
      <DataGrid
        key={`${view.opened}-${view.sheet}`} ref={grid} aria-label="Your table" className="studio-grid" columns={columns} rows={rows}
        rowHeight={32} headerRowHeight={56} rowClass={(row) => (out.has(row.at) ? "text-muted-foreground line-through" : undefined)}
      />
    </Shown>
  );
}

const NameOnly = ({ name }: { name: string }) => <span className="flex h-full items-center"><span className={NAME} title={name}>{name}</span></span>;

/** The sampling design before it is filled in. */
export function RunsGrid({ design, outputs }: { design: GeneratedDesign; outputs: string[] }) {
  const rows = useMemo(() => Array.from({ length: design.nRuns }, (_, at): Row => ({ at })), [design]);

  const columns = useMemo((): ColumnOrColumnGroup<Row>[] => {
    const number = "text-right tabular-nums";

    return [
      { key: RUN_ID, name: RUN_ID, width: 80, frozen: true, headerCellClass: QUIET, cellClass: `bg-muted! text-muted-foreground ${number}`, renderCell: ({ row }) => row.at },
      {
        name: "Inputs", headerCellClass: QUIET,
        children: design.problem.names.map((name, j) => ({
          key: `input-${j}`, name, width: columnWidth(name), renderHeaderCell: () => <NameOnly name={name} />, cellClass: number,
          renderCell: ({ row }) => short(design.samples[row.at * design.nParams + j]),
        })),
      },
      {
        name: "Results of your model", headerCellClass: QUIET,
        children: outputs.map((name, j) => ({
          key: `output-${j}`, name, width: widthOf(Math.max(160, columnWidth(name)), j === outputs.length - 1), renderHeaderCell: () => <NameOnly name={name} />,
          cellClass: "bg-output/10! text-muted-foreground", renderCell: () => "you fill this in",
        })),
      },
    ];
  }, [design, outputs]);

  return <DataGrid aria-label="Sampling design" className="studio-grid" columns={columns} rows={rows} rowHeight={32} headerRowHeight={48} />;
}
