/** Numbers as the page writes them: plain decimals, and powers of ten for very small and very large values. */

/** A p-value: two decimals, and three below 0.1. */
export const pText = (p: number) => (Number.isFinite(p) ? p.toFixed(p < 0.1 ? 3 : 2) : "–");

/** Below this a decimal shows mostly zeros. */
const SMALL = 1e-3;

const LARGE = 1e5;

const MINUS = "\u2212";

const RAISED = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];

const needsPower = (v: number) => v !== 0 && Number.isFinite(v) && (Math.abs(v) < SMALL || Math.abs(v) >= LARGE);

/** The power of ten after rounding, so that 9.99e-4 reads 1.0 × 10⁻³ and not 10.0 × 10⁻⁴. */
const exponentOf = (v: number, decimals = 1) => Number(v.toExponential(decimals).split("e")[1]);

const signed = (text: string) => text.replace("-", MINUS);

/** An exponent for text that cannot hold markup, such as a chart. */
const raised = (n: number) => `${n < 0 ? "⁻" : ""}${Array.from(String(Math.abs(n)), (d) => RAISED[Number(d)]).join("")}`;

/** A number in pieces. Without an exponent, `digits` is the whole number. */
export interface NumberParts {
  digits: string;
  exponent: number | null;
}

export function numberParts(v: number, decimals = 3): NumberParts {
  if (!Number.isFinite(v)) return { digits: "–", exponent: null };

  if (v === 0) return { digits: "0", exponent: null };

  if (!needsPower(v)) return { digits: signed(v.toFixed(decimals)), exponent: null };
  const exponent = exponentOf(v);

  return { digits: signed((v / 10 ** exponent).toFixed(1)), exponent };
}

const join = ({ digits, exponent }: NumberParts) => (exponent === null ? digits : `${digits} × 10${raised(exponent)}`);

/** One number as text, for charts and tooltips. */
export const numberText = (v: number, decimals = 3) => join(numberParts(v, decimals));

/** One number in words that a screen reader can say. */
export function spokenNumber(v: number, decimals = 4): string {
  const { digits, exponent } = numberParts(v, decimals);
  const said = digits.replace(MINUS, "minus ");

  return exponent === null ? said : `${said} times 10 to the power ${exponent < 0 ? "minus " : ""}${Math.abs(exponent)}`;
}

/** Significant digits for reading, without trailing zeros. */
export function shortText(v: number, significant = 4): string {
  if (!Number.isFinite(v)) return "–";

  if (!needsPower(v)) return signed(String(Number(v.toPrecision(significant))));
  const exponent = exponentOf(v, significant - 1);

  return join({ digits: signed(String(Number((v / 10 ** exponent).toPrecision(significant)))), exponent });
}

/** An estimate with its interval, as distances from the estimate. */
export interface EstimateParts {
  centre: string;
  /** The one distance when both sides round to the same. Otherwise null. */
  same: string | null;
  /** The ends of the interval, when the estimate lies outside it. Two distances with the same sign would mislead. Otherwise null. */
  range: string | null;
  /** The two distances with their signs. */
  up: string;
  down: string;
  /** The power of ten that belongs to all of them. */
  exponent: number | null;
}

/**
 * Write `value` with the distances to `low` and `high`. All parts share their
 * decimals and their power of ten. A distance that is too small for the
 * decimals reads "<0.0001" and never 0, and so does the estimate. The value can lie outside the
 * interval. Then `range` gives its two ends.
 */
export function estimateParts(value: number, low: number, high: number, decimals = 3): EstimateParts | null {
  if (![value, low, high].every(Number.isFinite)) return null;
  // Two numbers that differ only by rounding are the same place.
  const from = (end: number) => (Math.abs(end - value) <= 1e-12 * Math.abs(value) ? 0 : end - value);
  const [up, down] = [from(high), from(low)];
  const largest = Math.max(Math.abs(value), Math.abs(up), Math.abs(down));
  const exponent = needsPower(largest) ? exponentOf(largest) : null;
  const [v, u, d] = [value, up, down].map((x) => (exponent === null ? x : x / 10 ** exponent));
  const usual = exponent === null ? decimals : exponent > 0 ? 2 : 1;
  const least = 0.5 * 10 ** -usual;
  const lost = (x: number) => x !== 0 && Math.abs(x) < least;
  // One more digit when the interval or a small value would read as zero.
  const places = usual + (lost(Math.max(Math.abs(u), Math.abs(d))) || (exponent === null && needsPower(v)) ? 1 : 0);

  const size = (x: number) => {
    if (x === 0) return "0";
    const text = Math.abs(x).toFixed(places);

    return x !== 0 && Number(text) === 0 ? `<${(10 ** -places).toFixed(places)}` : text;
  };

  const [above, below] = [size(u), size(d)];
  const written = (x: number) => (x < 0 ? `${size(x).startsWith("<") ? ">" : ""}${MINUS}${size(x).replace("<", "")}` : size(x));

  return {
    // An estimate that is too small for the decimals has a size, like a distance. It never reads 0.
    centre: written(v),
    range: u < 0 || d > 0 ? `${written(v + d)} to ${written(v + u)}` : null,
    same: u >= 0 && d <= 0 && above === below ? above : null,
    up: `${u < 0 ? MINUS : "+"}${above}`,
    down: `${d > 0 ? "+" : MINUS}${below}`,
    exponent,
  };
}

/**
 * The labels of one axis. When one needs a power of ten, all share the same
 * one, so that they compare at a glance. The step between the ticks sets the
 * digits, so that two labels never read the same. A narrow axis far from zero
 * stays plain: 101,310 and 101,320 need all their digits.
 */
export function axisText(ticks: number[]): (v: number) => string {
  const largest = Math.max(0, ...ticks.map(Math.abs));
  const step = ticks.slice(1).reduce((least, t, i) => (t === ticks[i] ? least : Math.min(least, Math.abs(t - ticks[i]))), largest);
  const digits = largest > 0 ? Math.min(17, Math.max(4, Math.floor(Math.log10(largest)) - Math.floor(Math.log10(step)) + 2)) : 4;
  const exponent = ticks.some(needsPower) && largest > 0 && (digits === 4 || largest < SMALL || largest >= 1e9) ? exponentOf(largest, 3) : null;
  const write = (v: number) => signed(String(Number(v.toPrecision(digits))));

  return (v) => (v === 0 || exponent === null ? write(v) : `${write(v / 10 ** exponent)}×10${raised(exponent)}`);
}
