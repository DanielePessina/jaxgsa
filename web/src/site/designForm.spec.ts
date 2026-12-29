import { describe, expect, it } from "vitest";
import {
  DEFAULT_DESIGN_FORM,
  designConfig,
  designFormErrors,
  efastDefaultPoints,
  efastMinPoints,
  morrisLevelsWarning,
  plannedRuns,
} from "./designForm";

const form = (over: Partial<typeof DEFAULT_DESIGN_FORM> = {}) => ({
  ...DEFAULT_DESIGN_FORM,
  ...over,
});

describe("designFormErrors", () => {
  it("requires a power of 2 for Sobol base N", () => {
    expect(designFormErrors("sobol", form({ baseN: "100" }), 3).baseN).toMatch(/power of 2/);
    expect(designFormErrors("sobol", form({ baseN: "8" }), 3).baseN).toBeDefined();
    expect(designFormErrors("sobol", form({ baseN: "" }), 3).baseN).toBeDefined();
    expect(designFormErrors("sobol", form({ baseN: "1024" }), 3)).toEqual({});
  });

  it("lets the eFAST points field stay empty", () => {
    expect(designFormErrors("efast", form({ nPerCurve: "" }), 3)).toEqual({});
    expect(designFormErrors("efast", form({ nPerCurve: "5" }), 3).nPerCurve).toMatch(/at least/);
    expect(designFormErrors("efast", form({ nPerCurve: String(efastMinPoints(3)) }), 3)).toEqual({});
  });

  it("checks the seed and Morris fields", () => {
    expect(designFormErrors("morris", form({ seed: "x" }), 3).seed).toBeDefined();
    expect(designFormErrors("morris", form({ nTrajectories: "1" }), 3).nTrajectories).toBeDefined();
    expect(designFormErrors("morris", form({ nLevels: "1.5" }), 3).nLevels).toBeDefined();
  });
});

describe("designConfig and plannedRuns", () => {
  it("falls back to the studio eFAST default, above the minimum", () => {
    const n = efastDefaultPoints(3);
    expect(n).toBeGreaterThanOrEqual(257);
    expect(n).toBeGreaterThanOrEqual(efastMinPoints(3));
    expect(designConfig("efast", form(), 3)).toMatchObject({ nPerCurve: n, M: 4 });
    expect(plannedRuns("efast", form(), 3)).toBe(n * 3);
  });

  it("reads Kucherenko samples as a minimum run budget", () => {
    // D=3: 7 blocks. ceil(100 / 7) = 15, next power of 2 is 16, so 16 * 7 = 112 runs.
    expect(plannedRuns("kucherenko", form({ nSamples: "100" }), 3)).toBe(16 * 7);
    // ceil(4096 / 7) = 586, next power of 2 is 1024.
    expect(plannedRuns("kucherenko", form({ nSamples: "4096" }), 3)).toBe(1024 * 7);
    // An exact fit stays: 16 * 7 = 112 gives base N 16.
    expect(plannedRuns("kucherenko", form({ nSamples: "112" }), 3)).toBe(112);
    expect(plannedRuns("kucherenko", form({ nSamples: "2" }), 3)).toBe(2 * 7);
  });

  it("makes as many random runs as the form says", () => {
    expect(designConfig("random", form({ nSamples: "150", seed: "4" }), 3)).toEqual({ nSamples: 150, seed: 4 });
    expect(plannedRuns("random", form({ nSamples: "150" }), 3)).toBe(150);
    expect(plannedRuns("random", form({ nSamples: "1" }), 3)).toBeNull();
  });

  it("returns null for an invalid form", () => {
    expect(plannedRuns("sobol", form({ baseN: "100" }), 3)).toBeNull();
  });
});

describe("morrisLevelsWarning", () => {
  it("warns for odd levels of 3 or more, as Python does", () => {
    expect(morrisLevelsWarning("3")).toContain("odd");
    expect(morrisLevelsWarning(" 7 ")).toContain("even value is recommended");
    expect(morrisLevelsWarning("4")).toBeNull();
    expect(morrisLevelsWarning("2")).toBeNull();
    expect(morrisLevelsWarning("1")).toBeNull();
    expect(morrisLevelsWarning("3.5")).toBeNull();
    expect(morrisLevelsWarning("")).toBeNull();
  });
});
