/** The size and the spread of an output, by the rules of `_core/moments.py`. */

/** The lowest and the highest value. */
export function extent(values: Float64Array): [low: number, high: number] {
  let low = values[0];
  let high = values[0];

  for (const v of values) {
    if (v < low) low = v;

    if (v > high) high = v;
  }

  return [low, high];
}

/** The power of 2 that brings a spread into [0.5, 1), as in `power_of_two_scale`. */
export function powerOfTwoScale(low: number, high: number): number {
  const spread = high - low;
  // Half of an overflowing spread is finite.
  const half = high / 2 - low / 2;
  const useHalf = !Number.isFinite(spread) && Number.isFinite(half);
  const size = useHalf ? half : Number.isFinite(spread) ? spread : 0;

  if (!(size > 0)) return 1;
  const exponent = Math.min(1022, Math.max(-1023, Math.floor(Math.log2(size)) + 1 + (useHalf ? 1 : 0)));

  return 2 ** -exponent;
}

/** "constant", or "tiny" when the variance is below the smallest normal float64, as Python's zero-variance check sees it. */
export function varianceState(values: Float64Array): "constant" | "tiny" | null {
  const [low, high] = extent(values);

  if (low === high) return "constant";
  let mean = 0;

  for (const v of values) mean += v / values.length;
  let variance = 0;

  for (const v of values) variance += (v - mean) ** 2 / values.length;

  return variance < 2 ** -1022 ? "tiny" : null;
}
