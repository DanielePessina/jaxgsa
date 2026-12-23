/** Parquet to a raw table. Unlike `site/upload.ts`, text columns are kept. */

import { parquetMetadata, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import { checkTableSize, type Cell, type RawTable } from "./cells";

type ParquetValue = Awaited<ReturnType<typeof parquetReadObjects>>[number][string];

function toCell(v: ParquetValue): Cell {
  if (v === null || v === undefined) return null;
  const kind = Object.prototype.toString.call(v);

  if (kind === "[object BigInt]") {
    const n = Number(v);

    return Number.isSafeInteger(n) ? n : String(v);
  }

  if (v instanceof Date) return { note: "date", text: v.toISOString() };

  if (kind === "[object Number]" || kind === "[object String]" || kind === "[object Boolean]") {
    // SAFETY: the tag check above leaves only these three primitive types.
    return v as string | number | boolean;
  }

  return { note: "other", text: "nested data" };
}

export async function readParquet(buffer: ArrayBuffer, source: string): Promise<RawTable> {
  try {
    const meta = parquetMetadata(buffer);

    checkTableSize(Number(meta.num_rows), Math.max(meta.schema.length - 1, 1), source);
    const names = meta.schema.slice(1).filter((s) => (s.num_children ?? 0) === 0).map((s) => s.name);
    const objects = await parquetReadObjects({ file: buffer, compressors });
    const headers = objects.length > 0 ? Object.keys(objects[0]) : names;
    const rows: Cell[][] = [headers, ...objects.map((o) => headers.map((h) => toCell(o[h])))];

    return {
      source,
      format: "parquet",
      sheets: [{ name: "Table", hidden: false, rows, raggedRows: [] }],
      notes: [],
    };
  } catch (err) {
    throw new Error(`Could not open ${source}: ${err instanceof Error ? err.message : String(err)}`);
  }
}
