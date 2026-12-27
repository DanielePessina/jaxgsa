import { beforeAll, describe, expect, it } from "vitest";
import { allclose, ISHIGAMI, SOBOL } from "@/goldens";
import { initJax } from "@/site/jaxKernels";
import { analyzeSobol } from "./analyze";
import { bootstrapSobol } from "./bootstrap";
import { sample } from "./sample";

// Analytical Ishigami indices (x3 has zero first-order and 0.2436 total).
const ISHIGAMI_S1 = [0.3139, 0.4424, 0.0];

const ISHIGAMI_ST = [0.5576, 0.4424, 0.2436];

const SANITY_TOL = 0.06;

// ---------------------------------------------------------------------------
// Golden fixture
// ---------------------------------------------------------------------------

describe("analyzeSobol vs golden fixture (saltelli-jansen, first/total, scalar)", () => {
  let S1: Float64Array;
  let ST: Float64Array;

  beforeAll(async () => {
    await initJax();
  });

  it("the golden identity-map premise holds: n == base_n * (D + 2)", () => {
    expect(SOBOL.x.length).toBe(SOBOL.config.base_n * (3 + 2));
    expect(SOBOL.y.length).toBe(SOBOL.x.length);
    expect(SOBOL.config.calc_second_order).toBe(false);
  });

  it("matches golden S1 within tolerance (identity expandedToUnique)", () => {
    const n = SOBOL.y.length;
    const expandedToUnique = Int32Array.from({ length: n }, (_, i) => i);

    const { S1: s1, ST: st } = analyzeSobol(SOBOL.y, 3, {
      expandedToUnique,
      baseN: SOBOL.config.base_n,
    });

    S1 = s1;
    ST = st;
    expect(allclose(S1, SOBOL.expected.S1, SOBOL.tolerance)).toBe(true);
  });

  it("matches golden ST within tolerance", () => {
    expect(allclose(ST, SOBOL.expected.ST, SOBOL.tolerance)).toBe(true);
  });

  it("returns shape-(3) arrays", () => {
    expect(S1.length).toBe(3);
    expect(ST.length).toBe(3);
  });
});

// ---------------------------------------------------------------------------
// Expansion path (dedup correctness)
// ---------------------------------------------------------------------------

describe("analyzeSobol expansion path vs direct expanded path", () => {
  let design: ReturnType<typeof sample>;
  let yUnique: Float64Array;
  let yExpanded: Float64Array;

  beforeAll(async () => {
    await initJax();
    // base_n=16, D=3, first/total, unscrambled: row 1 of the Sobol' sequence
    // is 0.5 in every dimension, so A_1 == B_1 and the design dedups.
    design = sample(ISHIGAMI.problem, 1000, {
      baseN: 16,
      calcSecondOrder: false,
      scramble: false,
      seed: 0,
      verbose: false,
    });
    yUnique = ISHIGAMI.evaluate(design);
    yExpanded = new Float64Array(design.nExpanded);

    for (let i = 0; i < design.nExpanded; i++) {
      yExpanded[i] = yUnique[design.expandedToUnique[i]];
    }
  });

  it("the design really has duplicate rows (n_expanded > n_unique)", () => {
    expect(design.nExpanded).toBe(16 * (3 + 2));
    expect(design.nExpanded).toBeGreaterThan(design.samples.length / design.nParams);
  });

  it("gather path (unique y + expandedToUnique) equals direct expanded path", () => {
    const direct = analyzeSobol(yExpanded, 3, { baseN: 16 });

    const gathered = analyzeSobol(yUnique, 3, {
      baseN: 16,
      expandedToUnique: design.expandedToUnique,
    });

    expect(allclose(direct.S1, Array.from(gathered.S1), { atol: 1e-12, rtol: 0 })).toBe(true);
    expect(allclose(direct.ST, Array.from(gathered.ST), { atol: 1e-12, rtol: 0 })).toBe(true);
    expect(allclose(gathered.S1, Array.from(direct.S1), { atol: 1e-12, rtol: 0 })).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Statistical sanity (JS sampler end-to-end)
// ---------------------------------------------------------------------------

describe("analyzeSobol statistical sanity on Ishigami (base_n=512, scrambled)", () => {
  let S1: Float64Array;
  let ST: Float64Array;

  beforeAll(async () => {
    await initJax();

    const design = sample(ISHIGAMI.problem, 1000, {
      baseN: 512,
      calcSecondOrder: false,
      scramble: true,
      seed: 1,
      verbose: false,
    });

    const yUnique = ISHIGAMI.evaluate(design);
    ({ S1, ST } = analyzeSobol(yUnique, 3, {
      expandedToUnique: design.expandedToUnique,
    }));
  });

  it("S1 lands within ±0.06 of the analytical first-order indices", () => {
    for (let j = 0; j < 3; j++) {
      expect(Math.abs(S1[j] - ISHIGAMI_S1[j])).toBeLessThanOrEqual(SANITY_TOL);
    }
  });

  it("ST lands within ±0.06 of the analytical total-order indices", () => {
    for (let j = 0; j < 3; j++) {
      expect(Math.abs(ST[j] - ISHIGAMI_ST[j])).toBeLessThanOrEqual(SANITY_TOL);
    }
  });

  it("all indices are finite", () => {
    for (const v of S1) expect(Number.isFinite(v)).toBe(true);

    for (const v of ST) expect(Number.isFinite(v)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

describe("analyzeSobol validation", () => {
  beforeAll(initJax);

  it("raises when n_expanded is not divisible by step = D + 2", () => {
    const y = new Float64Array(2561); // 2561 / 5 = 512.2
    expect(() => analyzeSobol(y, 3)).toThrow(/not a multiple of the Saltelli group size/);
  });

  it("raises when calcSecondOrder=true (S2 not ported)", () => {
    const y = new Float64Array(2560);
    expect(() => analyzeSobol(y, 3, { calcSecondOrder: true })).toThrow(
      /calcSecondOrder=true is not supported yet/,
    );
  });

  it("raises when an explicit baseN disagrees with the derived base_n", () => {
    const y = new Float64Array(2560); // derived base_n = 512
    expect(() => analyzeSobol(y, 3, { baseN: 256 })).toThrow(/does not match/);
  });
});

describe("bootstrapSobol equal A and B runs", () => {
  it("gives no interval at base N 65,536 when every A and B run is 3.3", () => {
    const D = 3;
    const baseN = 65_536;
    const step = D + 2;
    const y = new Float64Array(baseN * step);

    for (let i = 0; i < baseN; i++) {
      const at = i * step;
      y[at] = 3.3;
      y[at + step - 1] = 3.3;

      for (let j = 1; j <= D; j++) y[at + j] = 3.3 + 1e-9 * (j + 1);
    }

    const { conf } = bootstrapSobol(y, D, undefined, { resamples: 10, seed: 0 });

    for (const key of ["S1", "ST"] as const) {
      expect(Array.from(conf[key].low).every(Number.isNaN)).toBe(true);
      expect(Array.from(conf[key].high).every(Number.isNaN)).toBe(true);
    }
  });
});
