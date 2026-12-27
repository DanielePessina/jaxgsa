/**
 * Excel workbooks to a raw table, through hucre. Formulas are never run: a
 * formula cell gives the result Excel saved. A formula without a saved
 * result, an error and a date stay visible as notes, so nothing turns into
 * a blank without a word.
 */

import { readXlsx } from "hucre/xlsx";
import { checkTableSize, LIMITS, type Cell, type RawTable } from "./cells";
import { messageOf } from "@/lib/messageOf";
import { checkZip } from "./zipGuard";

function dateText(d: Date): string {
  const iso = d.toISOString();

  return iso.endsWith("T00:00:00.000Z") ? iso.slice(0, 10) : iso.slice(0, 19).replace("T", " ");
}

type HucreValue = string | number | boolean | Date | null;

function toCell(value: HucreValue): Cell {
  if (value instanceof Date) {
    return Number.isNaN(value.getTime())
      ? { note: "date", text: "invalid date" }
      : { note: "date", text: dateText(value) };
  }

  return value;
}

export async function readWorkbook(
  bytes: Uint8Array<ArrayBuffer>,
  source: string,
): Promise<RawTable> {
  try {
    await checkZip(bytes);
    const book = await readXlsx(bytes, { maxDecompressedBytes: LIMITS.unzippedBytes });

    const sheets = book.sheets.map((s) => {
      const width = s.rows.reduce((w, r) => Math.max(w, r.length), 0);

      checkTableSize(s.rows.length, width, `Sheet "${s.name}"`);

      const rows = s.rows.map((r) => r.map((v) => toCell(v)));

      for (const [key, cell] of s.cells ?? []) {
        const [r, c] = key.split(",").map(Number);

        if (rows[r] === undefined) continue;

        if (cell.type === "error") {
          rows[r][c] = { note: "error", text: String(cell.value) };
        } else if (cell.type === "formula" && (cell.formulaResult ?? null) === null) {
          rows[r][c] = { note: "formula", text: `=${cell.formula ?? ""}` };
        }
      }

      return {
        name: s.name,
        hidden: s.hidden === true || s.veryHidden === true,
        rows,
        raggedRows: [],
      };
    });

    return { source, format: "xlsx", sheets, notes: [] };
  } catch (err) {
    const why = messageOf(err);

    throw new Error(`Could not open ${source}: ${why.replace(/\.$/, "")}.`);
  }
}
