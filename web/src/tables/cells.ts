/**
 * The raw table model: what a file or a paste holds, before anyone decides
 * what the columns mean. Nothing is converted or dropped at this level.
 */

/** Between the cells of a text table. */
export type Delimiter = "," | ";" | "\t" | "|";

/** A cell that is not a plain value. `text` is what to show the user. */
export interface CellNote {
  note: "error" | "formula" | "date" | "other";
  text: string;
}

export type Cell = string | number | boolean | null | CellNote;

export interface RawSheet {
  name: string;
  hidden: boolean;
  /** `rows[r][c]` is the cell in spreadsheet row `r + 1`. Blank rows are kept. */
  rows: Cell[][];
  /**
   * Rows (0-based) whose cell count differs from the usual one. Set for
   * delimited text only, where a stray delimiter shifts the cells.
   */
  raggedRows: number[];
  /** The delimiter of a text table. Absent for a workbook or Parquet table. */
  delimiter?: Delimiter;
}

export interface RawTable {
  /** File name, or "pasted table". */
  source: string;
  format: "xlsx" | "text" | "parquet";
  sheets: RawSheet[];
  /** Facts the user should know about how the file was read. */
  notes: string[];
}

export function isNote(cell: Cell): cell is CellNote {
  return cell !== null && Object.prototype.toString.call(cell) === "[object Object]";
}

export function isText(cell: Cell): cell is string {
  return Object.prototype.toString.call(cell) === "[object String]";
}

export function isNumber(cell: Cell): cell is number {
  return Object.prototype.toString.call(cell) === "[object Number]";
}

export function isBlank(cell: Cell | undefined): boolean {
  return cell === null || cell === undefined || (isText(cell) && cell.trim() === "");
}

/** The text to show for a cell. */
export function cellText(cell: Cell | undefined): string {
  if (cell === null || cell === undefined) return "";

  return isNote(cell) ? cell.text : String(cell);
}

/** Spreadsheet column letters: 0 → A, 26 → AA. */
export function columnLetter(index: number): string {
  let out = "";

  for (let n = index + 1; n > 0; n = Math.floor((n - 1) / 26)) {
    out = String.fromCharCode(65 + ((n - 1) % 26)) + out;
  }

  return out;
}

/** A spreadsheet address such as `C12` from 0-based positions. */
export function address(row: number, column: number): string {
  return `${columnLetter(column)}${row + 1}`;
}

/** Limits for uploaded files. They protect the tab, not the numerics. */
export const LIMITS = {
  /** Raw size of any file. */
  fileBytes: 200 * 1024 * 1024,
  /** Raw size of a workbook. */
  workbookBytes: 50 * 1024 * 1024,
  /** Total size of a workbook after unzipping. */
  unzippedBytes: 250 * 1024 * 1024,
  /** Rows times columns of one table. */
  cells: 5_000_000,
  /** Rows of one table, as in Excel. Many short rows cost more than their cells. */
  rows: 1_048_576,
  /** Columns of one table. */
  columns: 5_000,
};

export function checkTableSize(rows: number, columns: number, where: string): void {
  if (columns > LIMITS.columns) {
    throw new Error(`${where} has ${columns} columns. The limit is ${LIMITS.columns}.`);
  }

  if (rows > LIMITS.rows) {
    throw new Error(`${where} has more than ${LIMITS.rows.toLocaleString("en")} rows, which is the limit.`);
  }

  if (rows * columns > LIMITS.cells) {
    throw new Error(
      `${where} is too large: ${rows.toLocaleString("en")} rows x ${columns} columns. ` +
        `The limit is ${LIMITS.cells.toLocaleString("en")} cells.`,
    );
  }
}
