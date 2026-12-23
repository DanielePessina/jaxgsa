/** The distribution of one input: a uniform range, or a normal with optional limits. */

import type { InputRange } from "./useStudy";
import { FIELD } from "./ui";

export function RangeFields({
  name,
  range,
  error,
  onChange,
}: {
  /** Used in the labels that a screen reader reads out. */
  name: string;
  range: InputRange;
  error: string | null;
  onChange: (next: InputRange) => void;
}) {
  const field = (key: "low" | "high" | "mean" | "variance" | "gLow" | "gHigh", label: string, placeholder = "") => (
    <input
      inputMode="decimal"
      aria-label={`${label} of ${name}`}
      aria-invalid={error !== null}
      placeholder={placeholder}
      title={label}
      className={`${FIELD} w-full tabular-nums`}
      value={range[key]}
      onChange={(e) => onChange({ ...range, [key]: e.target.value })}
    />
  );

  return (
    <span className="block space-y-1.5">
      <span className="flex items-center gap-1.5">
        {range.dist === "uniform" ? (
          <>
            {field("low", "Lowest value")}
            <span className="text-xs text-muted-foreground">to</span>
            {field("high", "Highest value")}
          </>
        ) : (
          <>
            {field("mean", "Mean", "mean")}
            {field("variance", "Variance", "variance")}
          </>
        )}
      </span>
      {range.dist === "gaussian" && (
        <span className="flex items-center gap-1.5">
          {field("gLow", "Lower limit", "no limit")}
          <span className="text-xs text-muted-foreground">to</span>
          {field("gHigh", "Upper limit", "no limit")}
        </span>
      )}
      {error && <span className="block text-xs text-destructive">{error}</span>}
    </span>
  );
}

export function DistSelect({ name, range, onChange }: { name: string; range: InputRange; onChange: (next: InputRange) => void }) {
  return (
    <select
      aria-label={`Distribution of ${name}`}
      className={`${FIELD} w-full cursor-pointer`}
      value={range.dist}
      onChange={(e) => onChange({ ...range, dist: e.target.value === "gaussian" ? "gaussian" : "uniform" })}
    >
      <option value="uniform">Any value in a range</option>
      <option value="gaussian">Normal distribution</option>
    </select>
  );
}
