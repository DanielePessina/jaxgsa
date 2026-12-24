/** Any supported file to a raw table. Runs inside `open.worker.ts`. */

import { LIMITS, type RawTable } from "./cells";
import { decodeText, readText } from "./readText";

const HELP = "Use .xlsx, .csv, .tsv or .parquet.";

const ACTIONS = {
  xls: "This is the old Excel format. Open it in Excel and save it as .xlsx.",
  xlsb: "Open it in Excel and save it as .xlsx.",
  ods: "Open it in your spreadsheet program and save it as .xlsx or .csv.",
  numbers: "Open it in Numbers and export it as Excel or CSV.",
  mat: "In MATLAB, use writetable(T, 'data.csv') to save a table.",
  npy: "Save it as a CSV with a header row, so the columns have names.",
  npz: "Save it as a CSV with a header row, so the columns have names.",
  pkl: "Pickle files can run code when they open, so they are refused. Use df.to_csv(...) instead.",
  joblib: "Joblib files can run code when they open, so they are refused. Use df.to_csv(...) instead.",
  pdf: "Copy the table into a spreadsheet first.",
  json: HELP,
  zip: "Unzip it first, then add the table inside.",
  gz: "Unzip it first, then add the table inside.",
} satisfies Record<string, string>;

function refusal(ext: string): string | undefined {
  return Object.entries(ACTIONS).find(([key]) => key === ext)?.[1];
}

export function extension(name: string): string {
  const dot = name.lastIndexOf(".");

  return dot < 0 ? "" : name.slice(dot + 1).toLowerCase();
}

function megabytes(bytes: number): string {
  return `${Math.round(bytes / 1024 / 1024)} MB`;
}

/** Check name and size only. Returns the problem in plain words, or null. */
export function refuseFile(name: string, size: number): string | null {
  const ext = extension(name);

  const action = refusal(ext);

  if (action !== undefined) return `${name} cannot be opened here. ${action}`;

  if (size === 0) return `${name} is empty.`;
  const limit = ext === "xlsx" || ext === "xlsm" ? LIMITS.workbookBytes : LIMITS.fileBytes;

  return size > limit ? `${name} is ${megabytes(size)}. The limit is ${megabytes(limit)}.` : null;
}

const starts = (bytes: Uint8Array, magic: number[]) => magic.every((b, i) => bytes[i] === b);

/** Open a table. The content decides the format, not the file extension. */
export async function openTable(buffer: ArrayBuffer, name: string): Promise<RawTable> {
  const refused = refuseFile(name, buffer.byteLength);

  if (refused) throw new Error(refused);
  const bytes = new Uint8Array(buffer);

  if (starts(bytes, [0x50, 0x4b])) {
    if (bytes.length > LIMITS.workbookBytes) {
      throw new Error(`${name} is ${megabytes(bytes.length)}. The limit is ${megabytes(LIMITS.workbookBytes)}.`);
    }

    // Loaded only when a workbook is opened.
    const { readWorkbook } = await import("./readWorkbook");

    return readWorkbook(bytes, name);
  }

  if (starts(bytes, [0xd0, 0xcf, 0x11, 0xe0])) {
    throw new Error(
      `${name} is an old .xls file or is protected with a password. Open it in Excel and save it as .xlsx without a password.`,
    );
  }

  if (starts(bytes, [0x50, 0x41, 0x52, 0x31])) {
    const { readParquet } = await import("./readParquet");

    return readParquet(buffer, name);
  }

  const { text, note } = decodeText(bytes);

  return readText(text, name, note ? [note] : []);
}
