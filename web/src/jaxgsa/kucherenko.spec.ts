import { beforeAll, describe, expect, it } from "vitest";
import { numpy as np } from "@jax-js/jax";
import { allclose, KUCHERENKO } from "@/goldens";
import { initJax } from "@/site/jaxKernels";
import { analyzeKucherenko } from "./kucherenko";
import { bootstrapKucherenko } from "./kucherenko/bootstrap";

describe("kucherenko port vs golden fixture", () => {
  let S1: Float64Array;
  let ST: Float64Array;
  let variance: Float64Array;

  beforeAll(async () => {
    await initJax();
    const x = np.array(KUCHERENKO.x, { dtype: np.float64 });
    const y = np.array(KUCHERENKO.y, { dtype: np.float64 });
    ({ S1, ST, variance } = analyzeKucherenko(x, y, false));
  });

  it("returns the golden shapes (S1/ST length 3, variance length 1)", () => {
    expect(S1.length).toBe(3);
    expect(ST.length).toBe(3);
    expect(variance.length).toBe(1);
  });

  it("matches golden S1 within tolerance", () => {
    expect(allclose(S1, KUCHERENKO.expected.S1, KUCHERENKO.tolerance)).toBe(true);
  });

  it("matches golden ST within tolerance", () => {
    expect(allclose(ST, KUCHERENKO.expected.ST, KUCHERENKO.tolerance)).toBe(true);
  });

  it("matches golden variance within tolerance", () => {
    expect(allclose(variance, [KUCHERENKO.expected.variance], KUCHERENKO.tolerance)).toBe(true);
  });

  it("has positive variance (finite, well-conditioned denominator)", () => {
    expect(variance[0]).toBeGreaterThan(0);
    expect(Number.isFinite(variance[0])).toBe(true);
  });
});

it("gives no interval when all joint outputs are equal, at a large N", () => {
  const D = 2;
  const n = 300_000;
  const y = new Float64Array(n * (2 * D + 1)).fill(3.3);

  for (let i = n; i < y.length; i++) y[i] += 1e-9 * (i % 7);
  const { conf } = bootstrapKucherenko(y, D, { resamples: 5, seed: 0 });

  for (const key of ["S1", "ST"] as const) expect([...conf[key].low, ...conf[key].high].every(Number.isNaN)).toBe(true);
});
