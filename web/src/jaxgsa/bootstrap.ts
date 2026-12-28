/**
 * Bootstrap confidence intervals, with the rules of the Python package:
 * resample the unit of the method with replacement, compute the indices of
 * every resample, and read the percentile interval off the draws. A NaN draw
 * is left out and counted (`_core/bootstrap.py`: `_ci_kernel`, `dropped_draws`).
 *
 * The random numbers are not those of JAX. The intervals of the two agree
 * statistically. With the same rows they agree to rounding, which the tests
 * check.
 */

export interface BootstrapOptions {
  resamples: number;
  /** The same seed gives the same intervals. */
  seed: number;
  /** Two-sided confidence level (default 0.95). */
  level?: number;
  /** Called now and then with the number of resamples that are done. */
  onDraws?: (done: number) => void;
  /** Rows of resample `r`, in place of random ones. The tests pass the rows that Python drew. */
  rows?: (r: number) => Int32Array;
}

export interface Interval {
  /** One value per input. NaN when every draw of that index is NaN. */
  low: Float64Array;
  high: Float64Array;
}

export interface Intervals<K extends string> {
  conf: Record<K, Interval>;
  /** Draws that were NaN and were left out. */
  droppedDraws: number;
}

/** A small generator of whole numbers (mulberry32), good enough to pick rows. */
export function generator(seed: number): () => number {
  let state = seed >>> 0;

  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);

    return (t ^ (t >>> 14)) >>> 0;
  };
}

/** How often each of the `n` rows was drawn. */
export function countRows(rows: Int32Array, n: number): Float64Array {
  const counts = new Float64Array(n);

  for (const row of rows) counts[row]++;

  return counts;
}

/** Percentile with linear interpolation, as `numpy.percentile`. `sorted` is not empty. */
function percentile(sorted: Float64Array, share: number): number {
  const at = share * (sorted.length - 1);
  const below = Math.floor(at);
  const low = sorted[below];

  return below + 1 < sorted.length ? low + (at - below) * (sorted[below + 1] - low) : low;
}

/**
 * Draw the resamples of `n` units and turn the indices of each into intervals.
 * `shiftTo` moves the draws of every index so that their mean is this estimate.
 */
export function bootstrap<K extends string>(
  names: readonly K[],
  n: number,
  nParams: number,
  options: BootstrapOptions,
  draw: (rows: Int32Array) => Record<K, Float64Array>,
  shiftTo?: Record<K, Float64Array>,
): Intervals<K> & { dropped: Record<K, number> } {
  const { resamples, seed, level = 0.95 } = options;

  if (!Number.isInteger(resamples) || resamples < 1) throw new Error(`bootstrap: resamples must be a whole number >= 1, got ${resamples}`);

  if (!(level > 0 && level < 1)) throw new Error(`bootstrap: level must be between 0 and 1, got ${level}`);
  const next = generator(seed);
  const random = new Int32Array(n);

  const drawRows = () => {
    // 2^32 is far above n, so the scaling favours no row by more than n / 2^32.
    for (let i = 0; i < n; i++) random[i] = Math.floor((next() / 4294967296) * n);

    return random;
  };

  const draws = Object.fromEntries(names.map((k) => [k, Array.from({ length: nParams }, () => new Float64Array(resamples))]));
  let told = performance.now();

  for (let r = 0; r < resamples; r++) {
    const got = draw(options.rows?.(r) ?? drawRows());

    for (const k of names) for (let d = 0; d < nParams; d++) draws[k][d][r] = got[k][d];

    if (options.onDraws && performance.now() - told > 200) {
      told = performance.now();
      options.onDraws(r + 1);
    }
  }

  const lost = names.map((k): [K, number] => [k, 0]);

  const conf = names.map((k, at): [K, Interval] => {
    const low = new Float64Array(nParams).fill(NaN);
    const high = new Float64Array(nParams).fill(NaN);

    for (let d = 0; d < nParams; d++) {
      const kept = draws[k][d].filter((v) => !Number.isNaN(v)).sort();

      if (kept.length === 0) continue;
      lost[at][1] += resamples - kept.length;
      const shift = shiftTo ? shiftTo[k][d] - kept.reduce((a, v) => a + v, 0) / kept.length : 0;
      low[d] = percentile(kept, (1 - level) / 2) + shift;
      high[d] = percentile(kept, (1 + level) / 2) + shift;
    }

    return [k, { low, high }];
  });

  // SAFETY: both have one entry for every name.
  return {
    conf: Object.fromEntries(conf) as Record<K, Interval>,
    dropped: Object.fromEntries(lost) as Record<K, number>,
    droppedDraws: lost.reduce((a, [, count]) => a + count, 0),
  };
}
