/**
 * Kucherenko sampler layout tests: the block-major sharing structure must
 * match the Python design exactly (verified against the golden's stored
 * design), and the indices on a JS-sampled design must reach the analytical
 * Ishigami values.
 */

import { beforeAll, describe, expect, it } from "vitest";
import { numpy as np } from "@jax-js/jax";
import { ISHIGAMI, KUCHERENKO } from "@/goldens";
import { initJax } from "@/site/jaxKernels";
import { analyzeKucherenko } from "@/jaxgsa/kucherenko";
import { kucherenkoBaseN, kucherenkoRuns, sampleKucherenkoDesign } from "./sample";

/**
 * Verify the intended sharing structure of a block-major design:
 * first-order block i keeps joint x_i and redraws the others; total block i
 * keeps the joint others and redraws x_i.
 */
function sharingStructure(x: number[][], D: number, N: number) {
  const joint = (k: number, j: number) => x[k][j];
  const first = (i: number, k: number, j: number) => x[(1 + i) * N + k][j];
  const total = (i: number, k: number, j: number) => x[(1 + D + i) * N + k][j];
  let firstOk = true;
  let totalOk = true;
  let firstOthersRedrawn = true;
  let totalOthersRedrawn = true;

  for (let k = 0; k < Math.min(N, 16); k++) {
    for (let i = 0; i < D; i++) {
      if (first(i, k, i) !== joint(k, i)) firstOk = false;

      if (total(i, k, i) === joint(k, i)) totalOthersRedrawn = false;

      for (let j = 0; j < D; j++) {
        if (j !== i) {
          if (first(i, k, j) === joint(k, j)) firstOthersRedrawn = false;

          if (total(i, k, j) !== joint(k, j)) totalOk = false;
        }
      }
    }
  }

  return { firstOk, totalOk, firstOthersRedrawn, totalOthersRedrawn };
}

function toRows(samples: Float64Array, D: number): number[][] {
  const rows: number[][] = [];
  const nRuns = samples.length / D;

  for (let r = 0; r < nRuns; r++) {
    const row: number[] = [];

    for (let j = 0; j < D; j++) row.push(samples[r * D + j]);
    rows.push(row);
  }

  return rows;
}

describe("kucherenko sampler: block-major sharing structure", () => {
  it("the python golden design satisfies the intended sharing", () => {
    const D = ISHIGAMI.problem.names.length;
    const N = KUCHERENKO.x.length / (2 * D + 1);
    expect(Number.isInteger(N)).toBe(true);
    const s = sharingStructure(KUCHERENKO.x, D, N);
    expect(s.firstOk).toBe(true);
    expect(s.firstOthersRedrawn).toBe(true);
    expect(s.totalOk).toBe(true);
    expect(s.totalOthersRedrawn).toBe(true);
  });

  it("the TS design satisfies the same sharing", () => {
    const design = sampleKucherenkoDesign(ISHIGAMI.problem, 512, 42);
    const D = design.nParams;
    const s = sharingStructure(toRows(design.samples, D), D, design.baseN);
    expect(s.firstOk).toBe(true);
    expect(s.firstOthersRedrawn).toBe(true);
    expect(s.totalOk).toBe(true);
    expect(s.totalOthersRedrawn).toBe(true);
  });

  it("has baseN * (2D+1) rows with a power-of-two base", () => {
    const design = sampleKucherenkoDesign(ISHIGAMI.problem, 300, 1);
    // ceil(300 / 7) = 43, next power of 2 is 64.
    expect(design.baseN).toBe(64);
    expect(design.samples.length / design.nParams).toBe(64 * 7);
  });

  it("is deterministic per seed and differs across seeds", () => {
    const a = sampleKucherenkoDesign(ISHIGAMI.problem, 64, 7);
    const b = sampleKucherenkoDesign(ISHIGAMI.problem, 64, 7);
    const c = sampleKucherenkoDesign(ISHIGAMI.problem, 64, 8);
    expect(Array.from(a.samples)).toEqual(Array.from(b.samples));
    expect(Array.from(a.samples)).not.toEqual(Array.from(c.samples));
  });
});

describe("kucherenko run budget (python: max(2, next_pow2(ceil(n_samples / n_blocks))))", () => {
  it("rounds the budget up to a power-of-2 base N", () => {
    expect(kucherenkoBaseN(100, 3)).toBe(16);
    expect(kucherenkoBaseN(112, 3)).toBe(16);
    expect(kucherenkoBaseN(113, 3)).toBe(32);
    expect(kucherenkoBaseN(2, 3)).toBe(2);
    expect(kucherenkoBaseN(4096, 3)).toBe(1024);
    expect(kucherenkoBaseN(4096, 5)).toBe(512);
  });

  it("gives at least the requested runs", () => {
    for (const n of [2, 50, 111, 112, 113, 1000, 4096, 5000]) {
      expect(kucherenkoRuns(n, 3)).toBeGreaterThanOrEqual(n);
    }
  });
});

describe("kucherenko sampler: indices on a JS-sampled design", () => {
  beforeAll(initJax);

  it("reaches the analytical Ishigami S1/ST", () => {
    const design = sampleKucherenkoDesign(ISHIGAMI.problem, 512, 3);
    const D = design.nParams;
    const nRuns = design.samples.length / D;
    const y = ISHIGAMI.evaluate(design);

    // SAFETY: sampler samples are stored as host Float64Array values.
    const xNp = np
      .array(design.samples as Float64Array<ArrayBuffer>, { dtype: np.float64 })
      .reshape([nRuns, D]);

    // SAFETY: the benchmark evaluator returns a host Float64Array.
    const yNp = np.array(y as Float64Array<ArrayBuffer>, { dtype: np.float64 });
    const { S1, ST } = analyzeKucherenko(xNp, yNp, false);

    const s1Exp = [0.314, 0.443, 0.0];
    const stExp = [0.558, 0.443, 0.244];

    for (let i = 0; i < 3; i++) {
      expect(Math.abs(S1[i] - s1Exp[i])).toBeLessThan(0.06);
      expect(Math.abs(ST[i] - stExp[i])).toBeLessThan(0.06);
    }
  });
});
