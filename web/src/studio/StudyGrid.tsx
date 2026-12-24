/** The user's table, or the empty run table of a study. */

import { createContext, useContext, useEffect, useMemo, useRef } from "react";
import { ChevronDown, CircleAlert } from "lucide-react";
import { DataGrid, type Column, type ColumnOrColumnGroup, type DataGridHandle } from "react-data-grid";
import "react-data-grid/lib/styles.css";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import type { GeneratedDesign } from "@/site/model";
import { cellText, isNumber, type Cell } from "@/tables/cells";
import { readNumber, RUN_ID, type DecimalMark, type Role, type TableColumn } from "@/tables/interpret";
import { ColumnSettings } from "./ColumnSettings";
import { short } from "./text";
import type { Study } from "./useStudy";

const DOT = { input: "bg-role-input", output: "bg-output", ignore: "bg-muted-foreground/40" } satisfies Record<Role, string>;

const GROUPS = [["input", "Inputs"], ["output", "Outputs"], ["ignore", "Ignored"]] as const satisfies readonly (readonly [Role, string])[];

const QUIET = "text-muted-foreground font-normal!";

/** Lets a header follow the study while the columns stay the same objects, so the grid does not measure them again. */
const Shown = createContext<Study | null>(null);

/** The second line of a header: the range of an input, or what the column holds. */
function rangeText(study: Study, column: TableColumn): string {
  const range = study.inputRanges.find((r) => r.index === column.index)?.range;

  if (range) return range.dist === "gaussian" ? `Normal, mean ${range.mean || "?"}` : `${range.low} to ${range.high}`;

  if (column.kind === "number") return `${short(column.min)} to ${short(column.max)}`;

  return column.kind === "empty" ? "Empty" : "Text";
}

/** Wide enough for the header, so the columns do not depend on the rows in view. */
const columnWidth = (name: string, range = "") => Math.min(280, Math.max(96, 36 + 7 * name.length, 50 + 6 * range.length));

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

  return (
    <Popover>
      <PopoverTrigger
        render={<button type="button" />}
        tabIndex={tabIndex}
        className={`-mx-2 flex h-full w-[calc(100%+1rem)] cursor-pointer items-center gap-1 px-2 text-left outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset ${range?.error ? "bg-destructive/15" : ""}`}
      >
        <span className="min-w-0 flex-1 leading-5">
          <span className="sr-only">Settings of </span>
          <span className="block truncate font-medium" title={column.name}>{column.name}</span>
          <span className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground">
            <span aria-hidden className={`size-2 shrink-0 rounded-full ${DOT[role]}`} />
            <span className="truncate">{rangeText(study, column)}</span>
          </span>
        </span>
        <ChevronDown aria-hidden className="size-3.5 shrink-0 text-muted-foreground" />
      </PopoverTrigger>
      <PopoverContent align="start" className="w-80 gap-4 p-4"><ColumnSettings study={study} column={column} /></PopoverContent>
    </Popover>
  );
}

interface Row {
  at: number;
}

export interface RowTarget {
  row: number;
}

export function StudyGrid({ study, target }: { study: Study; target: RowTarget | null }) {
  const { sheet, table, roles, recipe, rowProblems, view } = study;
  const grid = useRef<DataGridHandle>(null);
  const rows = useMemo(() => (table?.dataRows ?? []).map((at): Row => ({ at })), [table]);

  const columns = useMemo((): ColumnOrColumnGroup<Row>[] => {
    if (!sheet || !table) return [];
    const role = (c: TableColumn) => roles.get(c.index) ?? "ignore";
    const last = GROUPS.flatMap(([r]) => table.columns.filter((c) => role(c) === r)).at(-1);

    const column = (c: TableColumn): Column<Row> => {
      const used = role(c) === "output" || (role(c) === "input" && !recipe);
      const isBad = (row: Row) => used && !isNumber(readNumber(sheet.rows[row.at][c.index], table.decimalMark));

      return {
        key: String(c.index), name: c.name, resizable: true, width: widthOf(columnWidth(c.name, `${short(c.min)} to ${short(c.max)}`), c === last), minWidth: 80,
        cellClass: (row) =>
          `${c.kind === "number" ? "text-right tabular-nums" : ""} ${role(c) === "ignore" ? "text-muted-foreground" : ""} ${isBad(row) ? "bg-destructive/15! text-destructive-text" : ""}`,
        renderHeaderCell: ({ tabIndex }) => <HeaderCell column={c} tabIndex={tabIndex} />,
        renderCell: ({ row }) => {
          const text = shownText(sheet.rows[row.at][c.index], table.decimalMark);

          return isBad(row) ? <><CircleAlert aria-hidden className="mr-1.5 inline size-3.5 align-[-2px]" />{text || "blank"}</> : text;
        },
      };
    };

    return [
      {
        key: "row", name: "Row", width: 52, frozen: true, headerCellClass: QUIET,
        cellClass: "bg-muted! text-right text-muted-foreground tabular-nums", renderCell: ({ row }) => row.at + 1,
      },
      ...GROUPS.flatMap(([r, name]) => {
        const children = table.columns.filter((c) => role(c) === r).map(column);

        return children.length > 0 ? [{ name, children, headerCellClass: QUIET }] : [];
      }),
    ];
  }, [sheet, table, roles, recipe]);

  const out = useMemo(() => new Set(view.leaveOut ? rowProblems.map((p) => p.row) : []), [view.leaveOut, rowProblems]);

  // A click on a problem goes to its row.
  useEffect(() => {
    const rowIdx = target ? rows.findIndex((r) => r.at === target.row) : -1;

    if (rowIdx >= 0) grid.current?.setActivePosition({ rowIdx, idx: 0 }, { shouldFocus: true });
  }, [target, rows]);

  return (
    <Shown value={study}>
      <DataGrid
        key={`${view.opened}-${view.sheet}`} ref={grid} aria-label="Your table" className="studio-grid" columns={columns} rows={rows}
        rowHeight={32} headerRowHeight={48} rowClass={(row) => (out.has(row.at) ? "text-muted-foreground line-through" : undefined)}
      />
    </Shown>
  );
}

/** The run table before it is filled in. */
export function RunsGrid({ design, outputs }: { design: GeneratedDesign; outputs: string[] }) {
  const rows = useMemo(() => Array.from({ length: design.nRuns }, (_, at): Row => ({ at })), [design]);

  const columns = useMemo((): ColumnOrColumnGroup<Row>[] => {
    const number = "text-right tabular-nums";

    return [
      { key: RUN_ID, name: RUN_ID, width: 80, frozen: true, headerCellClass: QUIET, cellClass: `bg-muted! text-muted-foreground ${number}`, renderCell: ({ row }) => row.at },
      {
        name: "Inputs", headerCellClass: QUIET,
        children: design.problem.names.map((name, j) => ({
          key: `input-${j}`, name, width: columnWidth(name), headerCellClass: "font-medium!", cellClass: number,
          renderCell: ({ row }) => short(design.samples[row.at * design.nParams + j]),
        })),
      },
      {
        name: "Results of your model", headerCellClass: QUIET,
        children: outputs.map((name, j) => ({
          key: `output-${j}`, name, width: widthOf(Math.max(160, columnWidth(name)), j === outputs.length - 1), headerCellClass: "font-medium!",
          cellClass: "bg-output/10! text-muted-foreground", renderCell: () => "you fill this in",
        })),
      },
    ];
  }, [design, outputs]);

  return <DataGrid aria-label="Run table" className="studio-grid" columns={columns} rows={rows} rowHeight={32} headerRowHeight={40} />;
}
