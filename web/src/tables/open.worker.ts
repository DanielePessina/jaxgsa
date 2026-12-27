/** Opens files off the main thread, so a large file never freezes the page. */

import { openTable } from "./openTable";
import { messageOf } from "@/lib/messageOf";
import type { RawTable } from "./cells";

export interface OpenRequest {
  buffer: ArrayBuffer;
  name: string;
}

export type OpenReply = { ok: true; table: RawTable } | { ok: false; message: string };

self.onmessage = async (event: MessageEvent<OpenRequest>) => {
  let reply: OpenReply;

  try {
    reply = { ok: true, table: await openTable(event.data.buffer, event.data.name) };
  } catch (err) {
    reply = { ok: false, message: messageOf(err) };
  }

  self.postMessage(reply);
};
