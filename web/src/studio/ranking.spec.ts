import { describe, expect, it } from "vitest";
import { isInOrder, keepOrder, rankOrder, type RowOrder } from "./ranking";

const pce = { by: "pce ST", values: [1, 3, 2] };

const pawn = { by: "pawn pawn", values: [3, 1, 2] };

const auto = keepOrder(null, "abc", "table 1, y", pce);

const chosen: RowOrder = { inputs: "abc", from: "", by: pawn.by, rows: rankOrder(pawn.values), first: 1, chosen: true };

describe("keepOrder", () => {
  it("waits for the first complete numbers, then sorts", () => {
    expect(keepOrder(null, "abc", "table 1, y", null)).toBeNull();
    expect(auto).toEqual({ inputs: "abc", from: "table 1, y", by: "pce ST", rows: [1, 2, 0], first: 1, chosen: false });
  });

  it("does not sort again for the same numbers, also when another method arrives", () => {
    expect(keepOrder(auto, "abc", "table 1, y", pawn)).toBe(auto);
    expect(keepOrder(auto, "abc", "table 1, y", null)).toBe(auto);
  });

  it("sorts once for another output, and keeps the old order until its numbers are there", () => {
    expect(keepOrder(auto, "abc", "table 1, z", null)).toBe(auto);
    expect(keepOrder(auto, "abc", "table 1, z", pawn)?.rows).toEqual([0, 2, 1]);
  });

  it("keeps an order that the user chose, also for another output", () => {
    expect(keepOrder(chosen, "abc", "table 1, z", pce)).toBe(chosen);
  });

  it("starts again for other inputs", () => {
    expect(keepOrder(chosen, "ab", "table 2, y", null)).toBeNull();
    expect(keepOrder(chosen, "ab", "table 2, y", { by: "pce ST", values: [1, 2] })?.rows).toEqual([1, 0]);
  });
});

describe("isInOrder", () => {
  it.each([
    [[1, 2, 0], [1, 3, 2], true],
    [[0, 1, 2], [1, 3, 2], false],
    // The last digits of another engine.
    [[0, 1], [0.5, 0.5 + 1e-9], true],
    [[0, 1, 2], [2, NaN, 1], true],
  ])("%j with %j", (rows, values, want) => {
    expect(isInOrder(rows, values)).toBe(want);
  });
});
