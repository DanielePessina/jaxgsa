import { describe, expect, it } from "vitest";
import { axisText, estimateParts, numberText, shortText, spokenNumber } from "./numberText";

describe("numberText", () => {
  it.each([
    [0.5321, "0.532"],
    [0.001, "0.001"],
    [0.00017, "1.7 × 10⁻⁴"],
    [-0.00017, "−1.7 × 10⁻⁴"],
    [0.000996, "1.0 × 10⁻³"],
    [0, "0"],
    [1234567, "1.2 × 10⁶"],
    [-1.2, "−1.200"],
    [NaN, "–"],
  ])("writes %d", (v, want) => {
    expect(numberText(v)).toBe(want);
  });

  it("can be said aloud", () => {
    expect(spokenNumber(0.00017)).toBe("1.7 times 10 to the power minus 4");
    expect(spokenNumber(0.5321)).toBe("0.5321");
  });

  it("drops trailing zeros where digits do not line up", () => {
    expect([0.02399, 3e-7, 250, -0.5].map((v) => shortText(v))).toEqual(["0.02399", "3 × 10⁻⁷", "250", "−0.5"]);
  });
});

describe("estimateParts", () => {
  const text = (value: number, low: number, high: number, decimals?: number) => {
    const p = estimateParts(value, low, high, decimals);

    if (!p) return null;
    const inner = p.same === null ? `${p.centre} ${p.up} ${p.down}` : `${p.centre} ± ${p.same}`;

    return p.exponent === null ? inner : `(${inner}) e${p.exponent}`;
  };

  it.each<[string, number, number, number, string | null]>([
    ["one distance when both sides round to the same", 0.532, 0.529, 0.535, "0.532 ± 0.003"],
    ["two distances when they differ", 0.277, 0.249, 0.319, "0.277 +0.042 −0.028"],
    ["one power of ten for all parts", 1.7e-4, 1.5e-4, 1.9e-4, "(1.7 ± 0.2) e-4"],
    ["the power of the largest part", 3e-5, -1.7e-4, 2.3e-4, "(0.3 ± 2.0) e-4"],
    ["one more digit for a narrow interval", 0.5321, 0.5319, 0.5323, "0.5321 ± 0.0002"],
    ["never a distance of zero that is not zero", 0.5, 0.499999, 0.500001, "0.5000 ± <0.0001"],
    ["a true zero", 0, 0, 0, "0 ± 0"],
    ["a small value in a wide interval", 0.0004, -0.0016, 0.0024, "0.0004 ± 0.0020"],
    ["a value below its interval", 0.036, 0.048, 0.1, "0.036 +0.064 +0.012"],
    ["a value above its interval", 0.1, 0.05, 0.08, "0.100 −0.020 −0.050"],
    ["large values", 1.2e6, 1.1e6, 1.3e6, "(1.20 ± 0.10) e6"],
    ["nothing without an interval", 0.5, NaN, NaN, null],
  ])("%s", (_, value, low, high, want) => {
    expect(text(value, low, high)).toBe(want);
  });
});

describe("axisText", () => {
  it("is plain when it can be", () => {
    expect([0, 0.2, 0.4].map(axisText([0, 0.2, 0.4]))).toEqual(["0", "0.2", "0.4"]);
  });

  it("gives every label of an axis the same power of ten", () => {
    const ticks = [0, 0.0005, 0.001, 0.0015];
    expect(ticks.map(axisText(ticks))).toEqual(["0", "0.5×10⁻³", "1×10⁻³", "1.5×10⁻³"]);
    expect([0, 1e5, 2e5].map(axisText([0, 1e5, 2e5]))).toEqual(["0", "1×10⁵", "2×10⁵"]);
  });
});
