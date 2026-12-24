/** Words and numbers as the page shows them. */

export const plural = (n: number, word: string) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

/** Four significant digits, for reading rather than for copying. */
export const short = (v: number): string => (Number.isFinite(v) ? String(Number(v.toPrecision(4))) : "–");

/** "A, B and C" */
export const listText = (items: string[]): string =>
  items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;

/** An index with a fixed number of decimals, so that a column of them lines up. */
export function indexText(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return "–";

  return Math.abs(v) >= 1e5 ? v.toExponential(2) : v.toFixed(digits);
}

/** An expected time, without false precision. */
export const timeText = (seconds: number) => (seconds < 90 ? `${Math.ceil(seconds / 5) * 5} seconds` : plural(Math.round(seconds / 60), "minute"));

/** How long a calculation took. */
export const durationText = (ms: number): string => (ms < 1000 ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
