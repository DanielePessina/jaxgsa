import { describe, expect, it } from "vitest";
import { DEMOS } from "./demos";
import { blankRow, isProblemRows, rowsFromProblem, rowToSpec } from "./problemRows";

describe("rowToSpec", () => {
  it("round-trips every benchmark problem", () => {
    for (const { problem } of DEMOS) {
      expect(rowsFromProblem(problem).map((r) => rowToSpec(r).spec)).toEqual(problem.marginals);
    }
  });

  it.each([
    [{ low: "", high: "1" }, /must be numbers/],
    [{ low: "1,5", high: "2" }, /must be numbers/],
    [{ low: "0", high: "Infinity" }, /must be numbers/],
    [{ low: "1", high: "1" }, /below/],
    [{ dist: "gaussian" as const, mean: "0", variance: "0" }, /above 0/],
    [{ dist: "gaussian" as const, mean: "0", variance: "1", gLow: "2", gHigh: "1" }, /limit/],
    [{ dist: "gaussian" as const, mean: "0", variance: "1", gLow: "x" }, /limit/],
  ])("explains %j", (patch, message) => {
    const { spec, error } = rowToSpec({ ...blankRow(), ...patch });

    expect(spec).toBeNull();
    expect(error).toMatch(message);
  });
});

describe("isProblemRows", () => {
  it("accepts real rows and rejects empty or damaged ones", () => {
    const base = JSON.stringify(blankRow());
    const parse = (patch: string) => JSON.parse(`[${base.slice(0, -1)},${patch}}]`);

    expect(isProblemRows([blankRow()])).toBe(true);
    expect(isProblemRows([])).toBe(false);
    expect(isProblemRows(null)).toBe(false);
    expect(isProblemRows(parse('"dist":"weird"'))).toBe(false);
    expect(isProblemRows(parse('"low":3'))).toBe(false);
    expect(isProblemRows(parse('"name":null'))).toBe(false);
    expect(isProblemRows(JSON.parse("[null]"))).toBe(false);
    expect(isProblemRows(JSON.parse("[1]"))).toBe(false);
  });
});
