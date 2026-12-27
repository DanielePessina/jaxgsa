import { describe, expect, it } from "vitest";
import { allclose, BORGONOVO, ISHIGAMI } from "@/goldens";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { analyzeBorgonovo } from "./analyze";

describe("borgonovo port vs golden fixture", () => {
  it("matches the pinned Ishigami delta and S1 values", () => {
    const x = Float64Array.from(BORGONOVO.x.flat());
    const y = Float64Array.from(BORGONOVO.y);

    const { delta, S1 } = analyzeBorgonovo(ISHIGAMI.problem, x, y);

    expect(delta.length).toBe(3);
    expect(S1.length).toBe(3);

    expect(allclose(delta, BORGONOVO.expected.delta, BORGONOVO.tolerance)).toBe(true);
    expect(allclose(S1, BORGONOVO.expected.S1, BORGONOVO.tolerance)).toBe(true);
  });

  // `site/kernels.spec.ts` checks the scales and the constant outputs, for both engines.

  it("returns exactly zero for a constant input column", () => {
    const N = 64;
    const x = new Float64Array(N * 2);

    for (let i = 0; i < N; i++) {
      x[i * 2] = i / N; // varies
      x[i * 2 + 1] = 0.5; // constant
    }

    const y = new Float64Array(N);

    for (let i = 0; i < N; i++) y[i] = x[i * 2] + 1;

    const problem: ProblemSpec = {
      names: ["x1", "x2"],
      marginals: [
        { kind: "uniform", low: 0, high: 1 },
        { kind: "uniform", low: 0, high: 1 },
      ],
    };

    const { delta, S1 } = analyzeBorgonovo(problem, x, y);

    expect(delta[1]).toBe(0);
    expect(S1[1]).toBe(0);
    expect(delta[0]).toBeGreaterThan(0);
  });

  it("refuses categorical inputs and discrete outputs, as Python does", () => {
    const x = Float64Array.from({ length: 200 }, (_, i) => i % 97);
    const y = (values: number) => Float64Array.from({ length: 200 }, (_, i) => i % values);
    const number: ProblemSpec = { names: ["a"], marginals: [{ kind: "uniform", low: 0, high: 97 }] };
    const level: ProblemSpec = { names: ["a"], marginals: [{ kind: "categorical", probs: [0.5, 0.5] }] };
    expect(() => analyzeBorgonovo(level, x, y(50))).toThrow("categorical inputs are not supported");
    expect(() => analyzeBorgonovo(number, x, y(3))).toThrow("the output takes only 3 distinct values");
    expect(() => analyzeBorgonovo(number, x, y(20))).toThrow("only 20 distinct values");
    expect(() => analyzeBorgonovo(number, x, y(21))).not.toThrow();
    expect(analyzeBorgonovo(number, x, y(1)).delta[0]).toBe(0);
  });
});
