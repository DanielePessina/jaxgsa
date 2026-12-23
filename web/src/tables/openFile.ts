/** Main-thread entry: open a user's file in a worker that can be stopped. */

import type { RawTable } from "./cells";
import type { OpenReply, OpenRequest } from "./open.worker";
import { refuseFile } from "./openTable";

/** A file that takes longer than this is stopped. */
const TIMEOUT_MS = 60_000;

export async function openFile(file: File): Promise<RawTable> {
  const refused = refuseFile(file.name, file.size);

  if (refused) throw new Error(refused);
  const buffer = await file.arrayBuffer();
  const worker = new Worker(new URL("./open.worker.ts", import.meta.url), { type: "module" });

  try {
    return await new Promise<RawTable>((resolve, reject) => {
      const timer = setTimeout(
        () => reject(new Error(`${file.name} took too long to open. Save only the table you need as CSV.`)),
        TIMEOUT_MS,
      );

      worker.onmessage = (event: MessageEvent<OpenReply>) => {
        clearTimeout(timer);

        if (event.data.ok) resolve(event.data.table);
        else reject(new Error(event.data.message));
      };

      worker.onerror = () => {
        clearTimeout(timer);
        reject(new Error(`${file.name} could not be opened. It may be too large for this browser.`));
      };

      worker.postMessage({ buffer, name: file.name } satisfies OpenRequest, [buffer]);
    });
  } finally {
    worker.terminate();
  }
}
