/** One output that fails must not take the others with it. */

import { messageOf } from "@/lib/messageOf";
import { yColumnLabel, type FailedOutput, type YColumn } from "./model";

export const failedOutput = ({ output, time }: YColumn, reason: string): FailedOutput => ({ output: yColumnLabel(output, time), reason });

/** Without any good output, the method as a whole has failed. */
export function throwIfAllFailed(columns: YColumn[], failed: FailedOutput[]): void {
  if (failed.length > 0 && failed.length === columns.length) throw new Error(failed[0].reason);
}

/**
 * Compute all outputs in one call. When that fails, compute them one by one, to
 * find the output that causes it. The failures are added to `failed`.
 */
export function together<T>(columns: YColumn[], failed: FailedOutput[], run: (ys: Float64Array[]) => T[]): [YColumn, T][] {
  if (columns.length === 0) return [];

  try {
    return run(columns.map((c) => c.values)).map((r, k) => [columns[k], r]);
  } catch (err) {
    if (columns.length > 1) return columns.flatMap((c) => together([c], failed, run));
    failed.push(failedOutput(columns[0], messageOf(err)));

    return [];
  }
}
