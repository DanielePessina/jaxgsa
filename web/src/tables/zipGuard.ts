/**
 * Size check for a workbook before anything parses it. An .xlsx file is a
 * zip, and a small zip can hold gigabytes. The sizes written in the zip can
 * lie, so each entry is also unzipped once as a stream and counted.
 */

import { LIMITS } from "./cells";

const END = 0x06054b50;

const ENTRY = 0x02014b50;

interface ZipEntry {
  name: string;
  method: number;
  packed: number;
  unpacked: number;
  offset: number;
}

function listEntries(bytes: Uint8Array): ZipEntry[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let end = -1;

  for (let i = bytes.length - 22; i >= Math.max(0, bytes.length - 65_557); i--) {
    if (view.getUint32(i, true) === END) {
      end = i;
      break;
    }
  }

  if (end < 0) throw new Error("the file is damaged or not a workbook");

  const count = view.getUint16(end + 10, true);
  let at = view.getUint32(end + 16, true);

  // These values send a reader to a second (Zip64) list, which could differ from
  // the one checked here. A workbook under the size limit never needs it.
  if (count === 0xffff || at === 0xffffffff || view.getUint32(end + 12, true) === 0xffffffff) {
    throw new Error("the file uses the Zip64 format, which is not supported here. Open it in Excel and save it again");
  }

  const entries: ZipEntry[] = [];

  for (let i = 0; i < count; i++) {
    if (at + 46 > bytes.length || view.getUint32(at, true) !== ENTRY) {
      throw new Error("the file is damaged");
    }

    const nameLength = view.getUint16(at + 28, true);

    entries.push({
      name: new TextDecoder().decode(bytes.subarray(at + 46, at + 46 + nameLength)),
      method: view.getUint16(at + 10, true),
      packed: view.getUint32(at + 20, true),
      unpacked: view.getUint32(at + 24, true),
      offset: view.getUint32(at + 42, true),
    });
    at += 46 + nameLength + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
  }

  return entries;
}

function tooLarge(limit: number): Error {
  return new Error(
    `the workbook holds more than ${Math.round(limit / 1024 / 1024)} MB of data once unzipped. ` +
      "Save the one sheet you need as CSV",
  );
}

/** Throw when the unzipped workbook would pass `limit` bytes. */
export async function checkZip(
  bytes: Uint8Array<ArrayBuffer>,
  limit = LIMITS.unzippedBytes,
): Promise<void> {
  const entries = listEntries(bytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (!entries.some((e) => e.name.startsWith("xl/"))) {
    throw new Error("the file is a zip but not an Excel workbook");
  }

  // Zip64 writes 0xffffffff here, which is over the limit as well.
  if (entries.reduce((sum, e) => sum + e.unpacked, 0) > limit) throw tooLarge(limit);

  let total = 0;

  for (const e of entries) {
    if (e.offset + 30 > bytes.length) throw new Error("the file is damaged");

    const start =
      e.offset + 30 + view.getUint16(e.offset + 26, true) + view.getUint16(e.offset + 28, true);

    const packed = bytes.subarray(start, start + e.packed);

    if (e.method === 0) {
      total += packed.length;

      if (total > limit) throw tooLarge(limit);
      continue;
    }

    if (e.method !== 8) throw new Error("the workbook uses an unsupported compression");

    const reader = new Blob([packed])
      .stream()
      .pipeThrough(new DecompressionStream("deflate-raw"))
      .getReader();

    for (;;) {
      const { done, value } = await reader.read();

      if (done) break;
      total += value.length;

      if (total > limit) {
        await reader.cancel();
        throw tooLarge(limit);
      }
    }
  }
}
