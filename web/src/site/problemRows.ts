/**
 * The editable form of one input (every field is text, so a cleared field
 * stays cleared) and its check into a marginal.
 */

import type { MarginalSpec, ProblemSpec } from "@/jaxgsa/sampling";

export type DistKind = "uniform" | "gaussian";

export interface ProblemRow {
  name: string;
  dist: DistKind;
  low: string;
  high: string;
  mean: string;
  variance: string;
  gLow: string;
  gHigh: string;
}

interface RowSpecResult {
  spec: MarginalSpec | null;
  error: string | null;
}

export function blankRow(): ProblemRow {
  return {
    name: "",
    dist: "uniform",
    low: "0",
    high: "1",
    mean: "",
    variance: "",
    gLow: "",
    gHigh: "",
  };
}

/** Empty text, "Infinity" and "1,5" are not numbers here. */
const toNumber = (text: string) => (text.trim() === "" || !Number.isFinite(Number(text)) ? NaN : Number(text));

export function rowToSpec(row: Omit<ProblemRow, "name">): RowSpecResult {
  if (row.dist === "uniform") {
    const low = toNumber(row.low);
    const high = toNumber(row.high);

    if (Number.isNaN(low) || Number.isNaN(high)) {
      return { spec: null, error: "the lowest and highest value must be numbers" };
    }

    if (low >= high) return { spec: null, error: "the lowest value must be below the highest" };

    return { spec: { kind: "uniform", low, high }, error: null };
  }

  const mean = toNumber(row.mean);
  const variance = toNumber(row.variance);

  if (Number.isNaN(mean) || Number.isNaN(variance)) {
    return { spec: null, error: "the mean and variance must be numbers" };
  }

  if (variance <= 0) return { spec: null, error: "the variance must be above 0" };
  const low = row.gLow.trim() === "" ? undefined : toNumber(row.gLow);
  const high = row.gHigh.trim() === "" ? undefined : toNumber(row.gHigh);

  if (low !== undefined && Number.isNaN(low)) return { spec: null, error: "the lower limit must be a number" };

  if (high !== undefined && Number.isNaN(high)) return { spec: null, error: "the upper limit must be a number" };

  if (low !== undefined && high !== undefined && low >= high) {
    return { spec: null, error: "the lower limit must be below the upper limit" };
  }

  return { spec: { kind: "gaussian", mean, variance, low, high }, error: null };
}

export function rowsFromProblem(p: ProblemSpec): ProblemRow[] {
  return p.names.map((name, j) => {
    const m = p.marginals[j];

    if (m.kind === "uniform") {
      return {
        name,
        dist: "uniform" as const,
        low: String(m.low),
        high: String(m.high),
        mean: "",
        variance: "",
        gLow: "",
        gHigh: "",
      };
    }

    if (m.kind !== "gaussian") {
      throw new Error("categorical marginals are not ported yet");
    }

    return {
      name,
      dist: "gaussian" as const,
      low: "",
      high: "",
      mean: String(m.mean),
      variance: String(m.variance),
      gLow: m.low === undefined ? "" : String(m.low),
      gHigh: m.high === undefined ? "" : String(m.high),
    };
  });
}

const ROW_STRING_FIELDS = ["name", "low", "high", "mean", "variance", "gLow", "gHigh"] as const;

const isString = (v: ProblemRow[keyof ProblemRow] | null | undefined): boolean =>
  Object.prototype.toString.call(v) === "[object String]";

const isObject = (v: ProblemRow | null | undefined): v is ProblemRow =>
  Object.prototype.toString.call(v) === "[object Object]";

/**
 * Guard for rows read back from storage. The storage layer already drops
 * entries of an older version, so this only catches an empty or damaged list.
 */
export function isProblemRows(value: ProblemRow[] | null): value is ProblemRow[] {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every(
      (row) =>
        isObject(row) &&
        (row.dist === "uniform" || row.dist === "gaussian") &&
        ROW_STRING_FIELDS.every((key) => isString(row[key])),
    )
  );
}
