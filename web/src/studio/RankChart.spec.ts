import { describe, expect, it } from "vitest";
import { chartDomain, rankOrder, resolveCssVars, shortenLabel } from "./RankChart";

describe("RankChart helpers", () => {
  it("keeps zero and negative values inside the domain", () => {
    expect(chartDomain([-0.1, 0.6])).toEqual([-0.1, 0.6]);
    expect(chartDomain([0.2, 0.6])).toEqual([0, 0.6]);
    expect(chartDomain([0, Number.NaN, Infinity])).toEqual([0, 1]);
  });

  it("ranks from large to small, with ties in place and missing values last", () => {
    expect(rankOrder([0.1, Number.NaN, 0.5, 0.1])).toEqual([2, 0, 3, 1]);
  });

  it("shortens long labels only", () => {
    expect(shortenLabel("pH", 5)).toBe("pH");
    expect(shortenLabel("Temperature", 5)).toBe("Temp…");
  });

  it("replaces theme variables, and falls back when one has no value", () => {
    const look = (n: string) => (n === "--chart-zero" ? "#ddd" : "");

    expect(resolveCssVars('a="var(--chart-zero)" b="var(--gone)"', look, "#000")).toBe('a="#ddd" b="#000"');
  });
});
