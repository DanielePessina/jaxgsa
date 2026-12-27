/** The numbers behind the plot of one input against one output. */

/** Points in the picture. More of them only cover each other. The line uses every row. */
export const MAX_DOTS = 5000;

const SLICES = 8;

export interface Point {
  x: number;
  y: number;
}

/**
 * One row from each of `most` equal parts of the table. The place within a part
 * varies: a fixed step could miss every second level of a table with a pattern.
 * The same table always gives the same points.
 */
export function thinned(x: Float64Array, y: Float64Array, most = MAX_DOTS): Point[] {
  const count = Math.min(most, x.length);

  return Array.from({ length: count }, (_, k) => {
    const from = Math.floor((k * x.length) / count);
    const size = Math.floor(((k + 1) * x.length) / count) - from;
    const i = from + Math.floor(size * ((k * 0.6180339887498949) % 1));

    return { x: x[i], y: y[i] };
  });
}

/** The middle of numbers that are in order. */
function middleOf(sorted: Float64Array): number {
  const at = sorted.length >> 1;

  return sorted.length % 2 === 1 ? sorted[at] : (sorted[at - 1] + sorted[at]) / 2;
}

/** The first place in `sorted` that holds `v`, which is one of its values. */
function firstPlace(sorted: Float64Array, v: number): number {
  let low = 0;
  let high = sorted.length - 1;

  while (low < high) {
    const at = (low + high) >> 1;

    if (sorted[at] < v) low = at + 1;
    else high = at;
  }

  return low;
}

/**
 * The middle of the output in slices with equal numbers of rows. An input with
 * few levels gets one point per level, because a slice must not split a level.
 */
export function sliceMedians(x: Float64Array, y: Float64Array) {
  const inOrder = Float64Array.from(x).sort();
  const outputs = new Float64Array(y.length);
  const seen = new Uint32Array(x.length);

  // The outputs in the order of the input. This is many times faster than a sort of the row numbers.
  for (let i = 0; i < x.length; i++) {
    const place = firstPlace(inOrder, x[i]);
    outputs[place + seen[place]++] = y[i];
  }

  const starts = Array.from(seen.keys()).filter((i) => seen[i] > 0);
  const levels = starts.length <= SLICES;
  const slices = Math.min(SLICES, x.length);
  const cuts = levels ? starts : Array.from({ length: slices }, (_, s) => Math.floor((s * x.length) / slices));

  const points = cuts.map((from, s) => {
    const to = cuts[s + 1] ?? x.length;

    return { x: middleOf(inOrder.subarray(from, to)), y: middleOf(outputs.slice(from, to).sort()) } satisfies Point;
  });

  return { points, levels };
}

/** Round numbers for an axis, about `count` of them, from just below `low` to just above `high`. */
export function roundTicks(low: number, high: number, count: number): number[] {
  if (!(high > low)) return [low];
  const rough = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = power * (rough / power <= 1 ? 1 : rough / power <= 2 ? 2 : rough / power <= 5 ? 5 : 10);
  const first = Math.floor(low / step);

  // Whole multiples of the step. Adding the step again and again would add up rounding errors.
  return Array.from({ length: Math.ceil(high / step) - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}
