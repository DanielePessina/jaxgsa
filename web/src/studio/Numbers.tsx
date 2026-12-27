/** Numbers with a real superscript. A screen reader gets words. */

import { estimateParts, numberParts, shortText, spokenNumber } from "./numberText";

const signedText = (n: number) => `${n < 0 ? "\u2212" : ""}${Math.abs(n)}`;

const Power = ({ of }: { of: number | null }) => (of === null ? null : <>&thinsp;×&thinsp;10<sup>{signedText(of)}</sup></>);

export function NumberView({ value, decimals }: { value: number; decimals: number }) {
  const { digits, exponent } = numberParts(value, decimals);

  if (exponent === null) return <>{digits}</>;

  return <><span aria-hidden>{digits}<Power of={exponent} /></span><span className="sr-only">{spokenNumber(value)}</span></>;
}

/** The estimate and its 95% interval. One distance when both sides round to the same, two small ones when not. */
export function Estimate({ value, low, high, decimals }: { value: number; low: number; high: number; decimals: number }) {
  const parts = estimateParts(value, low, high, decimals);

  if (!parts) return <span className="font-semibold"><NumberView value={value} decimals={decimals} /></span>;
  const { centre, same, range, up, down, exponent } = parts;
  // In one line, a long one would run into the next column.
  const stacked = range !== null && (exponent !== null || centre.length + range.length > 17);
  const [from, to] = range?.split(" to ") ?? [];
  const [above, below] = stacked ? [`${from} to`, to] : [up, down];
  const quiet = "font-normal text-muted-foreground";

  return (
    <span title={`${shortText(value, 6)}, 95% interval ${shortText(low, 6)} to ${shortText(high, 6)}`}>
      <span aria-hidden className="inline-flex items-center whitespace-nowrap">
        {exponent !== null && <span className={quiet}>(</span>}
        <span className="font-semibold">{centre}</span>
        {range !== null && !stacked ? (
          <span className={`text-[0.6875rem] tracking-tight ${quiet}`}>&nbsp;({range})</span>
        ) : same === null || stacked ? (
          <span className={`ml-0.5 inline-flex flex-col text-[0.6875em] leading-[1.05] ${quiet}`}><span>{above}</span><span>{below}</span></span>
        ) : (
          <span className={quiet}>&thinsp;±&thinsp;{same}</span>
        )}
        {exponent !== null && <span className={quiet}>)<Power of={exponent} /></span>}
      </span>
      <span className="sr-only">{spokenNumber(value)}, 95% interval {spokenNumber(low)} to {spokenNumber(high)}</span>
    </span>
  );
}
