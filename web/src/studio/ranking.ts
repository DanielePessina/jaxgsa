/** Inputs drawn in the chart. The table below it lists every input. */
export const CHART_ROWS = 25;

/** Input positions from the largest value down. Values that are not finite come last. */
export function rankOrder(values: ArrayLike<number>): number[] {
  const key = (i: number) => (Number.isFinite(values[i]) ? values[i] : -Infinity);

  return Array.from({ length: values.length }, (_, i) => i).sort((a, b) => {
    const [ka, kb] = [key(a), key(b)];

    return ka === kb ? a - b : kb > ka ? 1 : -1;
  });
}

/** Names a column of the grid. */
export const gridColumnKey = (method: string, index: string) => `${method} ${index}`;

/** The order of the rows in the grid. It changes at most once without a click, so that nobody loses the place they read. */
export interface RowOrder {
  /** The inputs that `rows` counts. */
  inputs: string;
  /** The numbers behind the order: the table, its settings and the output. Not the engine. */
  from: string;
  /** The column that made the order. */
  by: string;
  rows: number[];
  /** The input that came first before any click. The plot starts with it. */
  first: number;
  /** The user sorted by a column. */
  chosen: boolean;
}

/**
 * The order after a change on the page. New numbers sort the rows once, when
 * the first column that counts is complete (`lead`). An order that the user
 * chose stays, also for another output, until the user sorts again.
 */
export function keepOrder(now: RowOrder | null, inputs: string, from: string, lead: { by: string; values: ArrayLike<number> } | null): RowOrder | null {
  const same = now?.inputs === inputs ? now : null;

  if (same?.chosen || same?.from === from || !lead) return same;
  const rows = rankOrder(lead.values);

  return { inputs, from, by: lead.by, rows, first: rows[0] ?? 0, chosen: false };
}

/** Whether the rows still run from the largest value of a column down. Two engines differ in the last digits. */
export function isInOrder(rows: number[], values: ArrayLike<number>): boolean {
  const list = rows.flatMap((i) => (Number.isFinite(values[i]) ? [values[i]] : []));
  const slack = 1e-6 * Math.max(0, ...list.map(Math.abs));

  return list.every((v, k) => k === 0 || v <= list[k - 1] + slack);
}

/** The place of every input, from 1. Equal values share a place. Null for a value that is not finite. */
export function ranks(values: ArrayLike<number>): (number | null)[] {
  const all = Array.from(values);

  return all.map((v) => (Number.isFinite(v) ? 1 + all.filter((w) => w > v).length : null));
}
