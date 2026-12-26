/** Main-thread entry: open a user's file in a worker that can be stopped. */

import type { RawTable } from "./cells";
import type { OpenReply, OpenRequest } from "./open.worker";
import { refuseFile } from "./openTable";

/** A file that takes longer than this is stopped. */
const TIMEOUT_MS = 60_000;

export async function openFile(file: File, signal?: AbortSignal): Promise<RawTable> {
  const refused = refuseFile(file.name, file.size);

  if (refused) throw new Error(refused);
  const buffer = await file.arrayBuffer();

  return openBuffer(buffer, file.name, signal);
}

/** Pasted text takes the same way as a file, so it can be stopped as well. */
export function openText(text: string, name: string, signal?: AbortSignal): Promise<RawTable> {
  return openBuffer(new TextEncoder().encode(text).buffer, name, signal);
}

async function openBuffer(buffer: ArrayBuffer, name: string, signal?: AbortSignal): Promise<RawTable> {
  if (signal?.aborted) throw new Error("Opening stopped.");
  const worker = new Worker(new URL("./open.worker.ts", import.meta.url), { type: "module" });

  try {
    return await new Promise<RawTable>((resolve, reject) => {
      const cleanup = () => {
        clearTimeout(timer);
        signal?.removeEventListener("abort", abort);
      };

      const abort = () => {
        cleanup();
        reject(new Error("Opening stopped."));
      };

      const timer = setTimeout(() => {
        cleanup();
        reject(new Error(`${name} took too long to open. Save only the table you need as CSV.`));
      }, TIMEOUT_MS);

      signal?.addEventListener("abort", abort, { once: true });

      worker.onmessage = (event: MessageEvent<OpenReply>) => {
        cleanup();

        if (event.data.ok) resolve(event.data.table);
        else reject(new Error(event.data.message));
      };

      worker.onerror = () => {
        cleanup();
        reject(new Error(`${name} could not be opened. It may be too large for this browser.`));
      };

      worker.postMessage({ buffer, name } satisfies OpenRequest, [buffer]);
    });
  } finally {
    worker.terminate();
  }
}
