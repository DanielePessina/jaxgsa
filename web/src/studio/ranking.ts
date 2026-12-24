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

/** The place of every input, from 1. Equal values share a place. Null for a value that is not finite. */
export function ranks(values: ArrayLike<number>): (number | null)[] {
  const all = Array.from(values);

  return all.map((v) => (Number.isFinite(v) ? 1 + all.filter((w) => w > v).length : null));
}
