/**
 * Delimited text (CSV, TSV, a paste) to a raw table. Cells stay text: the
 * decimal mark is decided later, where the user can see and change it.
 */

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
export function splitRecords(
  text: string,
  delimiter: Delimiter,
  maxRecords = Infinity,
): string[][] {
  const records: string[][] = [];
  let record: string[] = [];
  let field = "";
  let quoted = false;
  let wasQuoted = false;
  let quoteRow = 0;
  let cells = 0;

  // Counted while reading, so a hostile file stops before it fills the memory.
  const endField = () => {
    if (++cells > LIMITS.cells || record.length >= LIMITS.columns) checkTableSize(records.length + 1, record.length + 1, "The table");

    if (cells > LIMITS.cells) throw new Error(`The table is too large. The limit is ${LIMITS.cells.toLocaleString("en")} cells.`);
    record.push(wasQuoted ? field : field.trim());
    field = "";
    wasQuoted = false;
  };

  const endRecord = () => {
    endField();

    if (records.length >= LIMITS.rows) checkTableSize(records.length + 1, 1, "The table");
    records.push(record);
    record = [];
  };

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];

    if (quoted) {
      if (ch !== '"') field += ch;
      else if (text[i + 1] === '"') {
        field += '"';
        i++;
      } else quoted = false;
    } else if (ch === '"' && field.trim() === "") {
      quoted = true;
      wasQuoted = true;
      field = "";
      quoteRow = records.length + 1;
    } else if (ch === delimiter) endField();
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      endRecord();

      if (records.length >= maxRecords) return records;
    } else if (!wasQuoted || ch.trim() !== "") field += ch;
  }

  if (quoted) {
    throw new Error(`Row ${quoteRow} opens a quote (") that never closes.`);
  }

  if (field !== "" || record.length > 0 || wasQuoted) endRecord();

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

  const sheet: RawSheet = { name: "Table", hidden: false, rows, raggedRows };

  return {
    source,
    format: "text",
    sheets: [sheet],
    notes: widest > 1 ? [`Columns are separated by ${DELIMITER_NAMES[delimiter]}.`, ...notes] : notes,
  };
}
