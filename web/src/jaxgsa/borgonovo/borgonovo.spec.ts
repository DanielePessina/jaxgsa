import { describe, expect, it } from "vitest";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { loadBorgonovoGolden } from "@/goldens";
import { analyzeBorgonovo } from "./analyze";

const ishigami: ProblemSpec = {
  names: ["x1", "x2", "x3"],
  marginals: [
    { kind: "uniform", low: -Math.PI, high: Math.PI },
    { kind: "uniform", low: -Math.PI, high: Math.PI },
    { kind: "uniform", low: -Math.PI, high: Math.PI },
  ],
};

function approx(got: Float64Array, want: number[], { rtol, atol }: { rtol: number; atol: number }) {
  for (let i = 0; i < want.length; i++) {
    const err = Math.abs(got[i] - want[i]);

    expect(err).toBeLessThan(atol + rtol * Math.abs(want[i]));
  }
}

describe("borgonovo port vs golden fixture", () => {
  it("matches the pinned Ishigami delta and S1 values", () => {
    const golden = loadBorgonovoGolden();
    const x = Float64Array.from(golden.x.flat());
    const y = Float64Array.from(golden.y);

    const { delta, S1 } = analyzeBorgonovo(ishigami, x, y);

    expect(delta.length).toBe(3);
    expect(S1.length).toBe(3);

    approx(delta, golden.expected.delta, golden.tolerance);
    approx(S1, golden.expected.S1, golden.tolerance);
  });

  // Expected values from Python (`uv run`) for 800 rows of
  // y = scale * (sin(3a) + b^2 + 0.2 a c), with
  // x[i] = (i * 0.7548776662 + floor(i / 3) * 0.5698402909) % 1.
  const python = { delta: [0.5214458990523333, 0.6109408395471287, 0.5179542890891805], S1: [0.2061442232018517, 0.7064977264125042, 0.2564852930528481] };

  const problem: ProblemSpec = {
    names: ["a", "b", "c"],
    marginals: [
      { kind: "uniform", low: 0, high: 1 },
      { kind: "uniform", low: 0, high: 1 },
      { kind: "uniform", low: 0, high: 1 },
    ],
  };

  const xs = Float64Array.from({ length: 800 * 3 }, (_, i) => (i * 0.7548776662 + Math.floor(i / 3) * 0.5698402909) % 1);
  const base = Float64Array.from({ length: 800 }, (_, r) => Math.sin(3 * xs[3 * r]) + xs[3 * r + 1] ** 2 + 0.2 * xs[3 * r] * xs[3 * r + 2]);

  it.each([
    ["1", 1, python],
    ["1e-30", 1e-30, python],
    ["1e-150", 1e-150, python],
    ["1e-160", 1e-160, { delta: [0, 0, 0], S1: [0, 0, 0] }],
    ["1e-200", 1e-200, { delta: [0, 0, 0], S1: [0, 0, 0] }],
    ["1e200", 1e200, python],
  ] as const)("matches Python at output scale %s", (_label, factor, want) => {
    const got = analyzeBorgonovo(problem, xs, base.map((v) => v * factor));

    for (const key of ["delta", "S1"] as const) {
      want[key].forEach((value, d) => {
        if (value === 0) expect(got[key][d], `${key}[${d}] at ${factor}`).toBe(0);
        else expect(Math.abs(got[key][d] - value), `${key}[${d}] at ${factor}`).toBeLessThanOrEqual(1e-4 * Math.max(1, Math.abs(value)));
      });
    }
  });

  it.each([["0.1", 0.1], ["1e300", 1e300]] as const)("gives zero for a constant output of %s", (_label, value) => {
    const y = new Float64Array(800).fill(value);
    const { delta, S1 } = analyzeBorgonovo(problem, xs, y);

    expect([...delta]).toEqual([0, 0, 0]);
    expect([...S1]).toEqual([0, 0, 0]);
  });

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
