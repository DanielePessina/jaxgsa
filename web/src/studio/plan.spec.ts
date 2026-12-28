import { describe, expect, it, beforeAll } from "vitest";
import { discreteValues } from "@/jaxgsa/borgonovo/analyze";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { analyzeCloud, generateDesign } from "@/site/engine";
import { initJax, jaxKernels } from "@/site/jaxKernels";
import type { AnalysisResult, DesignConfig, DesignMethod } from "@/site/model";
import { computeJob } from "./compute";
import { GIVEN_METHODS } from "./methodFacts";
import { independentRuns, pawnFloor, strongLinks, whyNot, whyNotOutput, type PlanInput, type Sample } from "./plan";

const problem: ProblemSpec = {
  names: ["a", "b", "c"],
  marginals: Array.from({ length: 3 }, () => ({ kind: "uniform" as const, low: 0, high: 1 })),
};

let seed = 11;

const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;

function sampleOf(rows: number, effect: (row: Float64Array) => number = (r) => r[0] + r[1] * r[2]): Sample {
  const x = Float64Array.from({ length: rows * 3 }, random);
  const values = Float64Array.from({ length: rows }, (_, i) => effect(x.subarray(i * 3, i * 3 + 3)));

  return { x, columns: [{ output: "y", time: 0, values }], ids: Array.from({ length: rows }, (_, i) => i) };
}

const input = (patch: Partial<PlanInput> = {}): PlanInput => ({ problem, sample: sampleOf(400), design: null, complete: false, linked: [], elsewhere: false, ...patch });

const CONFIGS: Record<DesignMethod, DesignConfig> = {
  sobol: { baseN: 128, calcSecondOrder: false, seed: 1 },
  kucherenko: { nSamples: 900, seed: 1 },
  morris: { nTrajectories: 20, nLevels: 4, seed: 1 },
  efast: { nPerCurve: 257, M: 4, seed: 1 },
};

const design = (method: DesignMethod) => generateDesign(method, problem, CONFIGS[method]);

beforeAll(() => initJax());

describe("which rows of a design are independent", () => {
  it.each([["sobol", 256], ["kucherenko", 256]] as const)("finds %s runs that share no input value", (method, most) => {
    const d = design(method);
    const runs = independentRuns(d);
    expect(runs.length).toBeGreaterThan(100);
    expect(runs.length).toBeLessThanOrEqual(most);

    // A mixed row repeats the values of its base rows. Independent rows do not.
    for (let j = 0; j < 3; j++) {
      const column = runs.map((r) => d.samples[r * 3 + j]);
      expect(new Set(column).size).toBeGreaterThan(0.98 * runs.length);
    }

    expect(runs.length).toBeLessThan(d.nRuns / 2);
  });

  it.each(["morris", "efast"] as const)("uses no %s run for other methods, and says why", (method) => {
    const d = design(method);
    expect(independentRuns(d)).toEqual([]);

    for (const m of GIVEN_METHODS) {
      expect(whyNot(m, input({ design: d, complete: true }))).toContain("follow paths");
    }

    expect(whyNot(method, input({ design: d, complete: true }))).toBeNull();
    expect(whyNot(method, input({ design: d }))).toContain("every run");
  });
});

describe("which methods fit a table", () => {
  it("takes a random sample made here as a random sample, also with missing runs", () => {
    const d = generateDesign("random", problem, { nSamples: 200, seed: 1 });
    expect(independentRuns(d)).toHaveLength(200);

    for (const m of GIVEN_METHODS) expect(whyNot(m, input({ design: d }))).toBeNull();

    for (const m of ["sobol", "kucherenko", "efast", "morris"] as const) expect(whyNot(m, input({ design: d, complete: true }))).toContain("only for runs of a sampling design");
  });

  it("takes nothing for a design made elsewhere", () => {
    for (const m of GIVEN_METHODS) expect(whyNot(m, input({ elsewhere: true }))).toContain("not a random sample");

    for (const m of ["sobol", "kucherenko", "efast", "morris"] as const) expect(whyNot(m, input({ elsewhere: true }))).toContain("does not know the order");
  });

  it("runs Sobol on a design from elsewhere, but not when many independent rows show linked inputs", () => {
    const d = design("sobol");
    const linked = [{ a: "a", b: "b", correlation: 0.6 }];
    expect(whyNot("sobol", input({ design: d, complete: true }))).toBeNull();
    expect(whyNot("sobol", input({ design: d, complete: true, linked }))).toContain("a and b move together");
    // A short Sobol sequence can link inputs by chance.
    expect(whyNot("sobol", input({ design: d, complete: true, linked, sample: sampleOf(128) }))).toBeNull();
    expect(whyNot("sobol", input({ design: d, linked }))).toContain("every run");
  });

  it("takes every method for any table when the rows are enough and independent", () => {
    for (const m of GIVEN_METHODS) expect(whyNot(m, input())).toBeNull();
    expect(whyNot("sobol", input())).toContain("sampling design");
  });

  it("leaves PCE and Shapley out for linked inputs, few rows and a cut-off normal distribution", () => {
    const linked = [{ a: "a", b: "b", correlation: -0.6 }];

    for (const m of ["pce", "shapley"] as const) {
      expect(whyNot(m, input({ linked }))).toContain("a and b move together (correlation -0.60)");
      expect(whyNot(m, input({ sample: sampleOf(7) }))).toContain("at least 8 rows");
      const mixture = sampleOf(400);

      for (let i = 0; i < mixture.x.length; i += 3) mixture.x[i + 2] = 1 - mixture.x[i] - mixture.x[i + 1];
      expect(whyNot(m, input({ sample: mixture }))).toBe("c follows from a and b, so their effects cannot be told apart");
      expect(whyNot(m, input({ sample: sampleOf(8) }))).toBeNull();
      const marginals: ProblemSpec["marginals"] = [{ kind: "gaussian", mean: 0, variance: 1, low: -1 }, ...problem.marginals.slice(1)];
      expect(whyNot(m, input({ problem: { ...problem, marginals } }))).toContain("limits");
    }

    expect(whyNot("borgonovo", input({ linked }))).toBeNull();
  });

  it("takes HDMR for linked inputs and limits, but not for an input that follows from others or for few rows", () => {
    const linked = [{ a: "a", b: "b", correlation: -0.6 }];
    const marginals: ProblemSpec["marginals"] = [{ kind: "gaussian", mean: 0, variance: 1, low: -1 }, ...problem.marginals.slice(1)];
    expect(whyNot("hdmr", input({ linked, problem: { ...problem, marginals } }))).toBeNull();
    expect(whyNot("hdmr", input({ sample: sampleOf(26) }))).toBeNull();
    expect(whyNot("hdmr", input({ sample: sampleOf(25) }))).toBe("at least 26 rows are required. There are 25");
    const sample = sampleOf(100);
    const same = { ...sample, x: sample.x.map((v, i) => (i % problem.names.length === 1 ? 0.5 : v)) };
    expect(whyNot("hdmr", input({ sample: same }))).toBe("b has the same value in every row");
  });

  it("leaves VKOGA out for linked inputs, few rows and one input, but not for limits", () => {
    const linked = [{ a: "a", b: "b", correlation: -0.6 }];
    const marginals: ProblemSpec["marginals"] = [{ kind: "gaussian", mean: 0, variance: 1, low: -1 }, ...problem.marginals.slice(1)];
    expect(whyNot("vkoga", input({ linked }))).toBe("independent inputs are required, but a and b move together (correlation -0.60)");
    expect(whyNot("vkoga", input({ problem: { ...problem, marginals }, sample: sampleOf(10) }))).toBeNull();
    expect(whyNot("vkoga", input({ sample: sampleOf(9) }))).toBe("at least 10 rows are required. There are 9");
    const sample = sampleOf(100);
    const one = { ...sample, x: sample.x.filter((_, i) => i % problem.names.length === 0) };
    expect(whyNot("vkoga", input({ problem: { names: ["a"], marginals: marginals.slice(1, 2) }, sample: one }))).toBe("at least 2 inputs are required");
  });

  it("takes rank and HSIC for linked inputs and few rows", () => {
    const linked = [{ a: "a", b: "b", correlation: -0.6 }];
    expect(whyNot("rank", input({ linked }))).toBeNull();
    expect(whyNot("rank", input({ sample: sampleOf(3) }))).toBeNull();
    expect(whyNot("rank", input({ sample: sampleOf(2) }))).toBe("at least 3 rows are required. There are 2");
    expect(whyNot("hsic", input({ linked }))).toBeNull();
    expect(whyNot("hsic", input({ sample: sampleOf(4) }))).toBeNull();
    expect(whyNot("hsic", input({ sample: sampleOf(3) }))).toBe("at least 4 rows are required. There are 3");
  });

  it("does not take a chance link in a small table for a real one", () => {
    const link = { a: "a", b: "b", correlation: 0.4 };
    expect(strongLinks([link], 20)).toEqual([]);
    expect(strongLinks([link], 200)).toEqual([link]);
  });

  it("leaves the distribution methods out for few rows, and PAWN for a range that is mostly empty", () => {
    expect(whyNot("pawn", input({ sample: sampleOf(99) }))).toContain("at least 100 rows. There are 99");
    expect(whyNot("borgonovo", input({ sample: sampleOf(99) }))).toContain("at least 100");
    const marginals: ProblemSpec["marginals"] = [{ kind: "uniform", low: 0, high: 3 }, ...problem.marginals.slice(1)];
    expect(whyNot("pawn", input({ problem: { ...problem, marginals } }))).toContain("a fill less than half");
  });

  it("finds an output with few different values by the rule of the Python package", () => {
    expect(discreteValues(Float64Array.from({ length: 100 }, (_, i) => i % 20))).toBe(20);
    expect(discreteValues(Float64Array.from({ length: 99 }, (_, i) => i % 20))).toBe(0);
    expect(discreteValues(Float64Array.from({ length: 300 }, (_, i) => i % 21))).toBe(0);
  });

  it("leaves an output with one value out of the methods that share out the variance", () => {
    const same = { output: "y", time: 0, values: new Float64Array(100).fill(0.3) };

    for (const method of ["pce", "shapley", "hdmr", "vkoga", "rank"] as const) {
      expect(whyNotOutput(method, same)).toContain("the same value in every row");
      expect(whyNotOutput(method, { ...same, values: same.values.map((v, i) => (i === 4 ? 1 : v)) })).toBeNull();
    }
  });

  it("knows what PAWN gives an input without effect", () => {
    for (const rows of [200, 1000]) {
      const got = Array.from({ length: 20 }, () => {
        const s = sampleOf(rows, random);

        return Array.from(analyzeCloud(jaxKernels, "pawn", problem, s.x, { columns: s.columns, rowCount: rows, label: "" }, 1).slices[0].columns[0].values);
      }).flat();

      const mean = got.reduce((a, b) => a + b, 0) / got.length;
      expect(Math.abs(mean / pawnFloor(rows) - 1)).toBeLessThan(0.12);
    }
  });
});

it("one fit gives PCE and Shapley the same numbers as two fits", async () => {
  const sample = sampleOf(300);
  const y = { columns: sample.columns, rowCount: 300, label: "" };
  const together: AnalysisResult[] = [];
  await computeJob("jax", { problem, design: null, x: sample.x, y, methods: ["pce", "shapley"], order: 3 }, () => {}, (r) => together.push(r));
  expect(together.map((r) => r.method)).toEqual(["pce", "shapley"]);

  for (const result of together) {
    // SAFETY: the line above checked the two names.
    const alone = analyzeCloud(jaxKernels, result.method as "pce" | "shapley", problem, sample.x, y, 3);
    expect(result.settings).toEqual(alone.settings);
    expect(result.slices[0].columns.map((c) => c.key)).toEqual(alone.slices[0].columns.map((c) => c.key));
    alone.slices[0].columns.forEach((c, k) => c.values.forEach((v, i) => expect(result.slices[0].columns[k].values[i]).toBeCloseTo(v, 10)));
  }
});
