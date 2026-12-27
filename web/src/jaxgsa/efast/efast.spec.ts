import { beforeAll, describe, expect, it } from "vitest";
import { allclose, EFAST, ISHIGAMI } from "@/goldens";
import { initJax } from "@/site/jaxKernels";
import { analyzeEfast } from "./analyze";
import { frequencyPlan, minNPerCurve, sampleEfast } from "./sample";

describe("efast port vs golden fixture", () => {
  beforeAll(initJax);

  it("matches the pinned Ishigami S1/ST values", () => {
    const y = Float64Array.from(EFAST.y);

    const design = {
      samples: Float64Array.from(EFAST.x.flat()),
      nParams: 3,
      nPerCurve: EFAST.config.n_per_curve,
      M: EFAST.config.M,
    };

    const { S1, ST } = analyzeEfast(design, y);

    expect(allclose(S1, EFAST.expected.S1, EFAST.tolerance)).toBe(true);
    expect(allclose(ST, EFAST.expected.ST, EFAST.tolerance)).toBe(true);
  });

  it("builds a valid search-curve design with the expected row count", () => {
    const D = 3;
    const N = 256;
    const design = sampleEfast(ISHIGAMI.problem, N, { M: 4, seed: 42 });

    expect(design.nParams).toBe(D);
    expect(design.nPerCurve).toBe(N);
    expect(design.samples.length).toBe(N * D * D);

    const plan = frequencyPlan(D, N, 4);
    expect(plan.omega0).toBeGreaterThan(0);
    expect(plan.omegaCompl).toHaveLength(D - 1);
  });

  it("enforces the n_per_curve minimum", () => {
    expect(() => sampleEfast(ISHIGAMI.problem, 8, { M: 4 })).toThrow(/below the minimum/);
    expect(minNPerCurve(3, 4)).toBe(4 * 16 * 2 + 1);
  });

  it("gives a complete design for two inputs", () => {
    const { names, marginals } = ISHIGAMI.problem;
    const { samples } = sampleEfast({ names: names.slice(0, 2), marginals: marginals.slice(0, 2) }, 257, { M: 4 });

    expect(frequencyPlan(2, 257, 4).omegaCompl).toEqual([1]);
    expect(samples.every(Number.isFinite)).toBe(true);
  });

  it("moves the start of each curve with the seed", () => {
    const starts = [0, 1, 2, 3].map((seed) => sampleEfast(ISHIGAMI.problem, 129, { M: 4, seed }).samples[0]);

    expect(Math.max(...starts) - Math.min(...starts)).toBeGreaterThan(0.1);
  });
});
