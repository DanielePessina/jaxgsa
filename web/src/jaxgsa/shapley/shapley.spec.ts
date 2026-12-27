import { beforeAll, describe, expect, it } from "vitest";
import { numpy as np } from "@jax-js/jax";
import { allclose, ISHIGAMI, SHAPLEY } from "@/goldens";
import { initJax } from "@/site/jaxKernels";
import { analyzePce } from "../pce/analyze";
import { buildMultiIndex, sobolFromCoefficients } from "../pce/engine";
import { analyzeShapleyPce, shapleyFromPceCoefficients } from "./analyze";

// ---------------------------------------------------------------------------
// Pure aggregation unit test (hand-computed D=2 case)
// ---------------------------------------------------------------------------

describe("shapleyFromPceCoefficients aggregation (D=2, order 2)", () => {
  beforeAll(initJax);

  it("matches the hand-computed Sh/S1/ST from the multi-index", () => {
    const mi = buildMultiIndex(2, 2);
    // Rows: (0,0),(0,1),(1,0),(0,2),(1,1),(2,0).
    const coeffs = np.array([10, 1, 2, 3, 4, 5], { dtype: np.float64 });
    // partial = [1,4,9,16,25], total 55:
    //   Sh = [37/55, 18/55], S1 = [29/55, 10/55], ST = [45/55, 26/55]
    const Sh = shapleyFromPceCoefficients(coeffs.ref, mi);
    const { S1, ST } = sobolFromCoefficients(coeffs, mi);

    const close = (a: Float64Array, b: number[]) =>
      allclose(a, b, { atol: 1e-12, rtol: 0 });

    expect(close(Sh, [37 / 55, 18 / 55])).toBe(true);
    expect(close(S1, [29 / 55, 10 / 55])).toBe(true);
    expect(close(ST, [45 / 55, 26 / 55])).toBe(true);
    let shSum = 0;

    for (const v of Sh) shSum += v;
    expect(Math.abs(shSum - 1)).toBeLessThanOrEqual(1e-12);
  });
});

// ---------------------------------------------------------------------------
// Golden fixture (same 512-row cloud, order 9, backend pce)
// ---------------------------------------------------------------------------

describe("analyzeShapleyPce vs golden fixture (backend pce, order 9)", () => {
  let Sh: Float64Array;
  let S1: Float64Array;
  let ST: Float64Array;

  beforeAll(async () => {
    await initJax();
    const x = Float64Array.from(SHAPLEY.x.flat());
    const y = Float64Array.from(SHAPLEY.y);
    ({ Sh, S1, ST } = analyzeShapleyPce(ISHIGAMI.problem, x, y, {
      order: SHAPLEY.config.order,
    }));
  });

  it("the golden config uses the pce backend", () => {
    expect(SHAPLEY.config.backend).toBe("pce");
    expect(SHAPLEY.config.order).toBe(9);
  });

  it("matches golden Sh within tolerance", () => {
    expect(allclose(Sh, SHAPLEY.expected.Sh, SHAPLEY.tolerance)).toBe(true);
  });

  it("matches golden S1 within tolerance", () => {
    expect(allclose(S1, SHAPLEY.expected.S1, SHAPLEY.tolerance)).toBe(true);
  });

  it("matches golden ST within tolerance", () => {
    expect(allclose(ST, SHAPLEY.expected.ST, SHAPLEY.tolerance)).toBe(true);
  });

  it("Sh sums to 1 within 1e-9", () => {
    let sum = 0;

    for (const v of Sh) sum += v;
    expect(Math.abs(sum - 1)).toBeLessThanOrEqual(1e-9);
  });

  it("returns shape-(3) arrays", () => {
    expect(Sh.length).toBe(3);
    expect(S1.length).toBe(3);
    expect(ST.length).toBe(3);
  });
});

// ---------------------------------------------------------------------------
// Consistency: shapley S1/ST vs analyzePce S1/ST (same fit)
// ---------------------------------------------------------------------------

describe("analyzeShapleyPce consistency with analyzePce", () => {
  it("shapley S1/ST agree with analyzePce S1/ST within 1e-6", async () => {
    await initJax();
    const x = Float64Array.from(SHAPLEY.x.flat());
    const y = Float64Array.from(SHAPLEY.y);
    const opts = { order: SHAPLEY.config.order };
    const pce = analyzePce(ISHIGAMI.problem, x, y, opts);
    const sh = analyzeShapleyPce(ISHIGAMI.problem, x, y, opts);
    expect(allclose(sh.S1, Array.from(pce.S1), { atol: 1e-6, rtol: 0 })).toBe(true);
    expect(allclose(sh.ST, Array.from(pce.ST), { atol: 1e-6, rtol: 0 })).toBe(true);
  });
});