import { describe, expect, it } from "vitest";
import { inputColour } from "./inputLook";
import { roundTicks, sliceMedians, sliceSpreads, thinned } from "./scatter";

describe("thinned", () => {
  const rows = Float64Array.from({ length: 10_000 }, (_, i) => i);

  it("keeps every row of a small table", () => {
    expect(thinned(rows.subarray(0, 50), rows.subarray(0, 50)).map((p) => p.x)).toEqual(Array.from({ length: 50 }, (_, i) => i));
  });

  it("takes one row from each part of a large table, and none twice", () => {
    const x = thinned(rows, rows, 1000).map((p) => p.x);
    expect(x.map((v) => Math.floor(v / 10))).toEqual(Array.from({ length: 1000 }, (_, i) => i));
  });

  it("does not miss a level of a table with a pattern", () => {
    const levels = rows.map((v) => v % 2);
    const high = thinned(levels, rows, 5000).filter((p) => p.x === 1).length;
    expect(high / 5000).toBeCloseTo(0.5, 1);
  });
});

describe("sliceMedians", () => {
  it("gives the middle of slices with equal numbers of rows", () => {
    const x = Float64Array.from({ length: 80 }, (_, i) => 79 - i);
    const { points, levels } = sliceMedians(x, x.map((v) => 2 * v));
    expect(levels).toBe(false);
    expect(points).toEqual(Array.from({ length: 8 }, (_, s) => ({ x: 10 * s + 4.5, y: 20 * s + 9 })));
  });

  it("gives one point per level of an input with few levels", () => {
    const { points, levels } = sliceMedians(Float64Array.of(1, 2, 1, 2, 1), Float64Array.of(5, 1, 7, 3, 9));
    expect(levels).toBe(true);
    expect(points).toEqual([{ x: 1, y: 7 }, { x: 2, y: 2 }]);
  });
});

describe("sliceSpreads", () => {
  it("gives the mean and the middle 80% in each slice and for all rows", () => {
    const x = Float64Array.from({ length: 88 }, (_, i) => i);
    // The mean goes up with x, and the spread stays.
    const { slices, all, levels } = sliceSpreads(x, x);
    expect(levels).toBe(false);
    expect(slices).toHaveLength(8);
    expect(slices[1].x).toBe(16);
    expect(slices[1].mean).toBeCloseTo(16, 10);
    expect(slices[1].band[0]).toBeCloseTo(12, 10);
    expect(slices[1].band[1]).toBeCloseTo(20, 10);
    expect(all.mean).toBeCloseTo(43.5, 10);
    expect(all.band[1]).toBeCloseTo(78.3, 10);
  });

  it("uses more slices for more rows, up to 25, and one per level", () => {
    const x = Float64Array.from({ length: 4000 }, (_, i) => i);
    expect(sliceSpreads(x.subarray(0, 400), x.subarray(0, 400)).slices).toHaveLength(10);
    expect(sliceSpreads(x, x).slices).toHaveLength(25);
    const { slices, levels } = sliceSpreads(x.map((v) => v % 3), x);
    expect([slices.length, levels]).toEqual([3, true]);
  });
});

describe("roundTicks", () => {
  it.each([
    [60, 90, 6, [60, 65, 70, 75, 80, 85, 90]],
    [-0.31, 0.29, 3, [-0.4, -0.2, 0, 0.2, 0.4]],
    [0, 1, 5, [0, 0.2, 0.4, 0.6, 0.8, 1]],
    [3, 3, 5, [3]],
  ])("covers %d to %d", (low, high, count, ticks) => {
    expect(roundTicks(low, high, count)).toEqual(ticks);
  });
});

describe("inputColour", () => {
  it("gives each input a colour only when there are few", () => {
    expect(inputColour(6, 5, false)).toBe("var(--hue-6)");
    expect(inputColour(7, 5, false)).toBe("var(--unselected)");
    expect(inputColour(7, 5, true)).toBe("var(--selected)");
  });
});
