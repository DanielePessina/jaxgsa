import { describe, expect, it } from "vitest";
import { DEMOS } from "./demos";
import { blankRow, rowsFromProblem, rowToSpec } from "./problemRows";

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
