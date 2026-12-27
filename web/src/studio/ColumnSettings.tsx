/** Everything about one column: its use, and the range of an input. It opens from the column's header. */

import { useMemo } from "react";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { PopoverDescription, PopoverHeader, PopoverTitle } from "@/components/ui/popover";
import type { DistKind } from "@/site/problemRows";
import { isNumber } from "@/tables/cells";
import { readNumber, type Role, type TableColumn } from "@/tables/interpret";
import { Pick } from "./Pick";
import { short } from "./text";
import type { InputRange, Study } from "./useStudy";

export const DISTRIBUTIONS = [["uniform", "Uniform between two values"], ["gaussian", "Normal"]] as const satisfies readonly (readonly [DistKind, string])[];

const ROLES = [["input", "Input"], ["output", "Output"], ["ignore", "Ignored"]] as const satisfies readonly (readonly [Role, string])[];

const BINS = 16;

/** The usable numbers of a column, from the rows in use. */
function useValues(study: Study, column: TableColumn): number[] {
  const { sheet, table, rowProblems, view } = study;

  return useMemo(() => {
    const skip = new Set(view.leaveOut ? rowProblems.map((p) => p.row) : []);

    return (table?.dataRows ?? [])
      .filter((r) => !skip.has(r))
      .map((r) => readNumber(sheet?.rows[r][column.index], table?.decimalMark ?? "point"))
      .filter(isNumber);
  }, [sheet, table, column, rowProblems, view.leaveOut]);
}

function Histogram({ values, low, high, className }: { values: number[]; low: number; high: number; className: string }) {
  const bins = Array.from({ length: BINS }, () => 0);
  const span = high - low || 1;

  for (const v of values) bins[Math.min(BINS - 1, Math.floor((BINS * (v - low)) / span))]++;
  const top = Math.max(...bins, 1);

  return (
    <div aria-hidden className={`flex h-12 items-end gap-px ${className}`}>
      {bins.map((n, i) => <span key={i} className="flex-1 rounded-t-[1px] bg-current" style={{ height: `${(100 * n) / top}%` }} />)}
    </div>
  );
}

const FIELDS = {
  uniform: [["low", "Lowest value"], ["high", "Highest value"]],
  gaussian: [["mean", "Mean"], ["variance", "Variance"], ["gLow", "Lower limit"], ["gHigh", "Upper limit"]],
} as const satisfies Record<DistKind, readonly (readonly [keyof InputRange, string])[]>;

/** The fields of a distribution. The labels name the input for a screen reader. */
export function rangeFields(dist: DistKind) {
  return FIELDS[dist];
}

export function ColumnSettings({ study, column }: { study: Study; column: TableColumn }) {
  const role = study.roles.get(column.index) ?? "ignore";
  const range = study.inputRanges.find((r) => r.index === column.index);
  const values = useValues(study, column);
  const low = values.length > 0 ? values.reduce((a, v) => Math.min(a, v), Infinity) : column.min;
  const high = values.length > 0 ? values.reduce((a, v) => Math.max(a, v), -Infinity) : column.max;
  const guess = study.guesses?.get(column.index);

  /** A normal distribution starts from the mean and variance of the column. */
  const setDistribution = (dist: DistKind) => {
    if (!range) return;
    const mean = values.reduce((s, v) => s + v, 0) / values.length;
    const variance = values.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, values.length - 1);
    const start = dist === "gaussian" && range.range.mean === "" ? { mean: short(mean), variance: short(variance) } : {};
    study.setRange(column.name, { ...range.range, ...start, dist });
  };

  return (
    <>
      <PopoverHeader>
        <PopoverTitle>{column.name}</PopoverTitle>
        <PopoverDescription>
          Column {column.letter}
          {column.kind === "number" ? `, ${short(low)} to ${short(high)} in your table` : `, for example ${column.examples.slice(0, 2).join(", ") || "blank"}`}
        </PopoverDescription>
      </PopoverHeader>
      {column.kind === "number" && <Histogram values={values} low={low} high={high} className={role === "output" ? "text-output" : "text-chart-1"} />}
      <FieldGroup className="gap-4">
        {!(study.recipe && role !== "output" && guess?.role !== "output") && (
          <Field>
            <FieldLabel>Use this column as</FieldLabel>
            <Pick label={`Use of ${column.name}`} value={role} className="w-full" options={ROLES} onChange={(v) => study.setRole(column.index, v)} />
            {guess?.role === role && !study.view.roles.has(column.index) && <FieldDescription>A guess: {guess.reason}.</FieldDescription>}
          </Field>
        )}
        {range && (
          <>
            <Field>
              <FieldLabel>Distribution</FieldLabel>
              <Pick label={`Distribution of ${column.name}`} value={range.range.dist} className="w-full" options={DISTRIBUTIONS} onChange={setDistribution} />
            </Field>
            <div className="grid grid-cols-2 gap-4">
              {rangeFields(range.range.dist).map(([key, label]) => (
                <Field key={key} data-invalid={range.error !== null}>
                  <FieldLabel htmlFor={`${key}-${column.index}`}>{label}</FieldLabel>
                  <Input
                    id={`${key}-${column.index}`} inputMode="decimal" aria-invalid={range.error !== null} value={range.range[key]}
                    placeholder={key === "gLow" || key === "gHigh" ? "No limit" : undefined}
                    onChange={(e) => study.setRange(column.name, { ...range.range, [key]: e.target.value })}
                  />
                </Field>
              ))}
            </div>
            {range.error ? (
              <FieldError className="text-destructive-text">{range.error[0].toUpperCase()}{range.error.slice(1)}.</FieldError>
            ) : (
              <FieldDescription>
                {range.guessed ? "A guess: the lowest and highest value in your table. Change it if this input can go further." : "Set by you."}
              </FieldDescription>
            )}
          </>
        )}
      </FieldGroup>
    </>
  );
}
