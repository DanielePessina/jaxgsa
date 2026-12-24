/** An output with a very large unit gives the same indices as in an ordinary unit. */

import { beforeAll, describe, expect, it } from "vitest";
import { ishigami } from "@/jaxgsa/benchmarks";
import type { EfastDesign } from "@/jaxgsa/efast/sample";
import type { MorrisDesign } from "@/jaxgsa/morris/sample";
import type { SobolDesign } from "@/jaxgsa/sobol/sample";
import { demoById } from "./demos";
import { generateDesign } from "./engine";
import { initJax, jaxKernels as kernels } from "./jaxKernels";
import type { DesignConfig, DesignMethod } from "./model";

const { problem } = demoById("ishigami");

const OPTIONS = { resamples: 20, seed: 0 };

const SIZES: Record<DesignMethod, DesignConfig> = {
  sobol: { baseN: 64, calcSecondOrder: false, seed: 0 },
  morris: { nTrajectories: 10, nLevels: 4, seed: 0 },
  efast: { nPerCurve: 129, M: 4, seed: 0 },
  kucherenko: { nSamples: 64, seed: 0 },
};

beforeAll(() => initJax());

type Values = Float64Array | number | undefined | { low: Float64Array; high: Float64Array };

/** Every number of the results, in one list. A value that is missing becomes NaN, which no check accepts. */
function numbers(...results: (Values[] | Record<string, Values>)[]): number[] {
  return results.flatMap((r) => Object.values(r)).flatMap((v): number[] => {
    if (v instanceof Float64Array) return Array.from(v);

    if (v instanceof Object) return [...v.low, ...v.high];

    return [v ?? NaN];
  });
}

function design(method: DesignMethod) {
  const made = generateDesign(method, problem, SIZES[method]);
  const y = Float64Array.from({ length: made.nRuns }, (_, r) => ishigami(Array.from(made.samples.subarray(3 * r, 3 * r + 3))));

  return { made, y };
}

function expectSame(got: number[], want: number[], factor = 1) {
  expect(got).toHaveLength(want.length);
  expect(want.length).toBeGreaterThan(0);

  want.forEach((v, i) => {
    expect(Number.isFinite(got[i]), `number ${i} is ${got[i]}`).toBe(true);
    expect(Math.abs(got[i] / factor - v), `number ${i}`).toBeLessThanOrEqual(1e-9 * Math.max(1, Math.abs(v)));
  });
}

describe.each([1e155, -1e199])("the same output times %d", (factor) => {
  const large = (y: Float64Array) => y.map((v) => v * factor);

  it("Sobol", () => {
    const { made, y } = design("sobol");
    // SAFETY: the design was made for this method.
    const port = made.port as SobolDesign;
    const run = (v: Float64Array) => numbers({ ...kernels.sobol(port, v) }, kernels.intervals.sobol(port, v, OPTIONS).conf);
    expectSame(run(large(y)), run(y));
  });

  it("Morris, in the unit of the output", () => {
    const { made, y } = design("morris");
    // SAFETY: the design was made for this method.
    const port = made.port as MorrisDesign;
    const run = (v: Float64Array) => numbers(kernels.morris(port, v), kernels.intervals.morris(port, v, OPTIONS).conf);
    // A factor below zero turns mu around, and swaps the ends of its interval.
    expectSame(run(large(y)), run(factor < 0 ? y.map((v) => -v) : y), Math.abs(factor));
  });

  it("eFAST", async () => {
    const { made, y } = design("efast");
    // SAFETY: the design was made for this method.
    const port = made.port as EfastDesign;
    expectSame(numbers({ ...(await kernels.efast(port, large(y))) }), numbers({ ...(await kernels.efast(port, y)) }));
  });

  it("Kucherenko", () => {
    const { made, y } = design("kucherenko");
    const run = (v: Float64Array) => numbers({ ...kernels.kucherenko(made.samples, v, 3) }, kernels.intervals.kucherenko(v, 3, OPTIONS).conf);
    expectSame(run(large(y)), run(y));
  });

  describe("on any rows", () => {
    const x = Float64Array.from({ length: 600 }, (_, i) => Math.PI * (2 * ((((i % 3) * 0.17 + 0.5) + Math.floor(i / 3) * [0.7548776662, 0.5698402909, 0.8191725134][i % 3]) % 1) - 1));
    const y = Float64Array.from({ length: 200 }, (_, r) => ishigami(Array.from(x.subarray(3 * r, 3 * r + 3))));

    it("PCE and Shapley, with the fit in the unit of the output", () => {
      const [big, usual] = [large(y), y].map((v) => kernels.surrogate(problem, x, [v], 4)[0]);
      const shares = (f: typeof big) => numbers([f.S1, f.ST, f.Sh, f.diagnostics?.explainedVariance, f.diagnostics?.pivotShare]);
      const spread = (f: typeof big) => numbers([f.diagnostics?.cvRmse, f.diagnostics?.stdY]);
      expectSame(shares(big), shares(usual));
      expectSame(spread(big), spread(usual), Math.abs(factor));
      const intervals = (v: Float64Array) => numbers(kernels.intervals.surrogate(problem, x, [v], 4, OPTIONS)[0].conf);
      expectSame(intervals(large(y)), intervals(y));
    });

    it("Borgonovo and PAWN", () => {
      const run = (v: Float64Array) => numbers(
        kernels.borgonovo(problem, x, v), kernels.intervals.borgonovo(problem, x, v, OPTIONS).conf,
        kernels.pawn(problem, x, v), kernels.intervals.pawn(problem, x, v, OPTIONS).conf,
      );

      expectSame(run(large(y)), run(y));
    });
  });
});
