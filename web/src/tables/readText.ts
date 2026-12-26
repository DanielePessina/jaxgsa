/**
 * Delimited text (CSV, TSV, a paste) to a raw table. Cells stay text: the
 * decimal mark is decided later, where the user can see and change it.
 */

import Papa from "papaparse";
import { checkTableSize, LIMITS, type Cell, type RawSheet, type RawTable } from "./cells";

export type Delimiter = "," | ";" | "\t" | "|";

/** Checked in this order: a comma is last, because it can also be a decimal mark. */
const DELIMITERS: Delimiter[] = ["\t", ";", "|", ","];

const DELIMITER_NAMES: Record<Delimiter, string> = {
  ",": "commas",
  ";": "semicolons",
  "\t": "tabs",
  "|": "vertical bars",
};

/** Records looked at to find the delimiter. */
const SNIFF_RECORDS = 60;

export interface DecodedText {
  text: string;
  note: string | null;
}

/** Decode file bytes. Excel on Windows still writes Windows-1252 CSV files. */
export function decodeText(bytes: Uint8Array): DecodedText {
  if (bytes[0] === 0xff && bytes[1] === 0xfe) {
    return { text: new TextDecoder("utf-16le").decode(bytes), note: null };
  }

  if (bytes[0] === 0xfe && bytes[1] === 0xff) {
    return { text: new TextDecoder("utf-16be").decode(bytes), note: null };
  }

  try {
    return { text: new TextDecoder("utf-8", { fatal: true }).decode(bytes), note: null };
  } catch {
    return {
      text: new TextDecoder("windows-1252").decode(bytes),
      note: "The file is not UTF-8. It was read as Windows-1252. Check that accents and symbols look right.",
    };
  }
}

/** Split text into records of trimmed fields. Quotes may hold line breaks. */
export function splitRecords(text: string, delimiter: Delimiter, maxRecords = Infinity): string[][] {
  const records: string[][] = [];
  let cells = 0;
  let failure: Error | null = null;

  // One kind of line break, because a file can mix them.
  Papa.parse<string[]>(text.replace(/\r\n?/g, "\n"), {
    delimiter,
    newline: "\n",
    preview: Number.isFinite(maxRecords) ? maxRecords : 0,
    // Counted while reading, so a hostile file stops before it fills the memory.
    step: ({ data, errors }, parser) => {
      try {
        cells += data.length;

        if (errors.some((e) => e.code === "MissingQuotes")) throw new Error(`Row ${records.length + 1} opens a quote (") that never closes.`);
        checkTableSize(records.length + 1, data.length, "The table");

        if (cells > LIMITS.cells) throw new Error(`The table is too large. The limit is ${LIMITS.cells.toLocaleString("en")} cells.`);
        records.push(data.map((c) => c.trim()));
      } catch (err) {
        failure = err instanceof Error ? err : new Error(String(err));
        parser.abort();
      }
    },
  });

  if (failure) throw failure;

  // The line break at the end of the file opens no new row.
  if (records.at(-1)?.join("") === "" && records.at(-1)?.length === 1) records.pop();

  return records;
}

interface UsualWidth {
  width: number;
  share: number;
}

/** The cell count most rows share, looking only at rows with two or more cells. */
function usualWidth(records: string[][]): UsualWidth {
  const counts = new Map<number, number>();
  let filled = 0;

  for (const r of records) {
    if (r.every((c) => c === "")) continue;
    filled++;

    if (r.length > 1) counts.set(r.length, (counts.get(r.length) ?? 0) + 1);
  }

  let width = 1;
  let best = 0;

  for (const [w, n] of counts) {
    if (n > best || (n === best && w > width)) {
      width = w;
      best = n;
    }
  }

  return { width, share: filled === 0 ? 0 : best / filled };
}

export function detectDelimiter(text: string): Delimiter {
  let best: Delimiter = ",";
  let bestShare = 0;

  for (const d of DELIMITERS) {
    let share = 0;

    // Cut the sample: an unclosed quote under the wrong delimiter must not
    // scan the whole file.
    try {
      share = usualWidth(splitRecords(text.slice(0, 200_000), d, SNIFF_RECORDS)).share;
    } catch {
      continue;
    }

    if (share >= 0.7) return d;

    if (share > bestShare) {
      best = d;
      bestShare = share;
    }
  }

  return best;
}

/** Parse delimited text into a raw table with one sheet. */
export function readText(text: string, source: string, notes: string[] = []): RawTable {
  const body = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;

  if (body.trim() === "") throw new Error(`${source} is empty.`);

  if (body.includes("\u0000")) {
    throw new Error(`${source} is not a text table. Use .xlsx, .csv, .tsv or .parquet.`);
  }

  const delimiter = detectDelimiter(body);
  const records = splitRecords(body, delimiter);

  if (delimiter === "," && records.length >= 2 && records.every((r) => r.length === 1)) {
    const lines = body
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line !== "");

    const split = lines.map((line) => line.split(/\s+/));
    const width = split[0]?.length ?? 0;
    const numeric = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

    if (
      width >= 2 &&
      split.every((row) => row.length === width) &&
      split.slice(1).some((row) => row.filter((cell) => numeric.test(cell)).length > width / 2)
    ) {
      throw new Error(`${source} has columns separated by spaces. Use commas or tabs between the columns, or save the table as .csv or .tsv.`);
    }
  }

  const { width } = usualWidth(records);

  let widest = 0;
  const raggedRows: number[] = [];

  const rows = records.map((r, i): Cell[] => {
    let used = r.length;

    while (used > 0 && r[used - 1] === "") used--;
    widest = Math.max(widest, used);

    // Rows with fewer cells are ragged too, but title and blank rows are normal.
    if (used > width || (r.length > 1 && r.length < width && used > 1)) raggedRows.push(i);

    return r.map((c) => (c === "" ? null : c));
  });

  checkTableSize(rows.length, Math.max(widest, 1), source);

  const sheet: RawSheet = { name: "Table", hidden: false, rows, raggedRows, delimiter };

  return {
    source,
    format: "text",
    sheets: [sheet],
    notes: widest > 1 ? [`Columns are separated by ${DELIMITER_NAMES[delimiter]}.`, ...notes] : notes,
  };
}
