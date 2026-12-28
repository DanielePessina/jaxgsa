import { beforeAll, describe, expect, it } from "vitest";
import { ishigami } from "@/jaxgsa/benchmarks";
import { sampleKucherenkoDesign } from "@/jaxgsa/kucherenko/sample";
import { splitmix32 } from "@/jaxgsa/sobol/sampler";
import { analyzeCloud, analyzeGenerated, generateDesign } from "./engine";
import { initJax, jaxKernels } from "./jaxKernels";
import { classifyYColumn, type YData } from "./model";
import { demoById } from "./demos";

const ISHIGAMI_PROBLEM = demoById("ishigami").problem;

const single = (values: Float64Array): YData => ({
  columns: [{ output: "y", time: 0, values }],
  rowCount: values.length,
  label: "test",
});

describe("classifyYColumn (the _t{time} contract)", () => {
  it("maps numeric time suffixes to arbitrary finite coordinates", () => {
    expect(classifyYColumn("y_t0")).toEqual({ output: "y", time: 0 });
    expect(classifyYColumn("pressure_t12")).toEqual({ output: "pressure", time: 12 });
    expect(classifyYColumn("pressure_t0.5")).toEqual({ output: "pressure", time: 0.5 });
    expect(classifyYColumn("pressure_t-1.25")).toEqual({ output: "pressure", time: -1.25 });
    expect(classifyYColumn("pressure_t2e-3")).toEqual({ output: "pressure", time: 0.002 });
    expect(classifyYColumn("pressure_t-0")).toEqual({ output: "pressure", time: 0 });
  });

  it("treats anything else as time 0", () => {
    expect(classifyYColumn("y")).toEqual({ output: "y", time: 0 });
    expect(classifyYColumn("temp")).toEqual({ output: "temp", time: 0 });
  });

  it("escape hatch: foo_t2_t0 is the output foo_t2 at time 0", () => {
    expect(classifyYColumn("foo_t2_t0")).toEqual({ output: "foo_t2", time: 0 });
  });
});

describe("analyzeGenerated with multi-output Y (slice loop)", () => {
  beforeAll(initJax);

  it("computes one slice per (output, time) column", () => {
    const gen = generateDesign("sobol", ISHIGAMI_PROBLEM, {
      baseN: 64,
      calcSecondOrder: false,
      seed: 0,
    });

    const n = gen.nRuns;
    const y0 = new Float64Array(n);
    const y1 = new Float64Array(n);

    for (let r = 0; r < n; r++) {
      const row = Array.from(gen.samples.subarray(r * 3, r * 3 + 3));
      y0[r] = ishigami(row);
      y1[r] = 2 * ishigami(row);
    }

    const y: YData = {
      columns: [
        { output: "y", time: 0, values: y0 },
        { output: "y", time: 1, values: y1 },
      ],
      rowCount: n,
      label: "two slices",
    };

    const res = analyzeGenerated(jaxKernels, gen, y);
    expect(res.slices).toHaveLength(2);
    expect(res.slices.map((s) => [s.output, s.time])).toEqual([
      ["y", 0],
      ["y", 1],
    ]);

    for (const s of res.slices) {
      expect(s.columns.map((c) => c.key)).toEqual(["S1", "ST"]);
      expect(s.columns[0].values.length).toBe(3);
    }

    // Sobol indices are invariant to scaling of Y: both slices agree.
    for (let j = 0; j < res.slices[0].columns[0].values.length; j++) {
      expect(res.slices[0].columns[0].values[j]).toBeCloseTo(
        res.slices[1].columns[0].values[j],
        6,
      );
    }

    expect(res.settings["base_n"]).toBe("64");
  });
});

describe("sampleKucherenkoDesign", () => {
  it("builds base_n * (2D + 1) rows in physical units with the block layout", () => {
    const design = sampleKucherenkoDesign(ISHIGAMI_PROBLEM, 100, 42);
    const D = 3;
    expect(design.baseN).toBe(16);
    expect(design.samples.length / D).toBe(16 * (2 * D + 1));

    for (let i = 0; i < design.samples.length; i++) {
      expect(design.samples[i]).toBeGreaterThanOrEqual(-Math.PI);
      expect(design.samples[i]).toBeLessThanOrEqual(Math.PI);
    }
  });

  it("keeps joint x_i in the first-order block and redraws the others (block-major)", () => {
    const design = sampleKucherenkoDesign(ISHIGAMI_PROBLEM, 8, 1);
    const D = 3;
    const baseN = design.baseN;
    const blocks = 2 * D + 1;
    expect(design.samples.length / D).toBe(baseN * blocks);

    for (let k = 0; k < baseN; k++) {
      const joint = design.samples.subarray(k * D, k * D + D);
      const first = design.samples.subarray((baseN + k) * D, (baseN + k) * D + D);
      expect(first[0]).toBe(joint[0]); // x1 kept from the joint row
      expect(first[1]).not.toBe(joint[1]); // x2 redrawn
      expect(first[2]).not.toBe(joint[2]); // x3 redrawn
    }
  });
});

describe("new-method engine wiring (borgonovo, pawn, efast)", () => {
  beforeAll(initJax);

  it("runs borgonovo and pawn through analyzeCloud on a demo cloud", () => {
    const demo = demoById("linear");
    const design = generateDesign("sobol", demo.problem, { baseN: 64, calcSecondOrder: false, seed: 0 });
    const x = design.samples;
    const yData = single(demo.evaluate(design));

    const borg = analyzeCloud(jaxKernels, "borgonovo", demo.problem, x, yData, 0);
    expect(borg.method).toBe("borgonovo");
    expect(borg.slices[0].columns.map((c) => c.key)).toEqual(["delta", "S1"]);

    const pawn = analyzeCloud(jaxKernels, "pawn", demo.problem, x, yData, 0);
    expect(pawn.method).toBe("pawn");
    expect(pawn.slices[0].columns.map((c) => c.key)).toEqual(["pawn"]);
  });

  it("warns and gives zero when a Borgonovo output has zero variance", () => {
    const own = {
      names: ["a", "b"],
      marginals: [
        { kind: "uniform" as const, low: 0, high: 1 },
        { kind: "uniform" as const, low: 0, high: 1 },
      ],
    };

    const x = Float64Array.from({ length: 200 * 2 }, (_, i) => (i * 0.7548776662 + Math.floor(i / 2) * 0.5698402909) % 1);
    const yData: YData = { columns: [{ output: "y", time: 0, values: new Float64Array(200).fill(1e300) }], rowCount: 200, label: "constant" };
    const res = analyzeCloud(jaxKernels, "borgonovo", own, x, yData, 0);

    expect([...res.slices[0].columns[0].values]).toEqual([0, 0]);
    expect([...res.slices[0].columns[1].values]).toEqual([0, 0]);
    expect(res.warnings?.some((w) => /zero variance/.test(w))).toBe(true);
  });

  it("generates and analyzes an efast design end to end", () => {
    const demo = demoById("linear");
    const gen = generateDesign("efast", demo.problem, { nPerCurve: 256, M: 4, seed: 0 });
    expect(gen.method).toBe("efast");
    expect(gen.samples.length / demo.problem.names.length).toBe(256 * 3);

    const y = demo.evaluate(gen);

    const yData: YData = {
      columns: [{ output: "y", time: 0, values: y }],
      rowCount: y.length,
      label: "demo efast",
    };

    const res = analyzeGenerated(jaxKernels, gen, yData);
    expect(res.slices[0].columns.map((c) => c.key)).toEqual(["S1", "ST"]);
    expect(res.slices[0].columns[0].values.length).toBe(3);
  });
});

describe("PCE through analyzeCloud", () => {
  it("rejects an invalid PCE order instead of running order 0", async () => {
    await initJax();

    const demo = demoById("linear");

    const design = generateDesign("sobol", demo.problem, {
      baseN: 64,
      calcSecondOrder: false,
      seed: 0,
    });

    const y = single(demo.evaluate(design));

    for (const bad of [0, 2.5, -1, NaN]) {
      expect(() => analyzeCloud(jaxKernels, "pce", demo.problem, design.samples, y, bad)).toThrow(/order/);
    }
  });

  it("records the effective order, the request, the fit and a warning when the order is lowered", async () => {
    await initJax();

    const demo = demoById("linear");

    const design = generateDesign("sobol", demo.problem, {
      baseN: 16,
      calcSecondOrder: false,
      seed: 0,
    });

    const y = single(demo.evaluate(design));
    const result = analyzeCloud(jaxKernels, "pce", demo.problem, design.samples, y, 10);

    expect(result.settings.order_requested).toBe(10);
    expect(result.settings.order).toBeLessThan(10);
    expect(result.slices[0].fit).toBeDefined();
    expect(result.warnings?.some((w) => /lowered from 10/.test(w))).toBe(true);
  });

  it("runs PCE on the generated Sobol demo inputs and outputs", async () => {
    await initJax();

    const demo = demoById("linear");

    const design = generateDesign("sobol", demo.problem, {
      baseN: 64,
      calcSecondOrder: false,
      seed: 0,
    });

    const y = single(demo.evaluate(design));

    const result = analyzeCloud(jaxKernels, "pce", demo.problem, design.samples, y, 3);

    expect(result.slices[0].columns[0].values).toHaveLength(3);
    expect(result.slices[0].columns[0].values[0]).toBeCloseTo(1 / 14, 2);
  });
});

describe("zero-variance warnings", () => {
  it("says why PCE and Shapley have no value for an output near 1e-200", () => {
    const demo = demoById("linear");
    const design = generateDesign("sobol", demo.problem, { baseN: 64, calcSecondOrder: false, seed: 0 });
    const values = Float64Array.from(demo.evaluate(design), (v) => v * 1e-200);
    const y = single(values);

    for (const method of ["pce", "shapley"] as const) {
      const res = analyzeCloud(jaxKernels, method, demo.problem, design.samples, y, 3);
      expect(res.slices[0].columns.every((c) => Array.from(c.values).every(Number.isNaN))).toBe(true);
      expect(res.warnings?.some((w) => /variance of y is too small/.test(w))).toBe(true);
    }
  });

  it("treats a variance below the normal numbers as too small for PCE and Shapley", () => {
    const demo = demoById("linear");
    const design = generateDesign("sobol", demo.problem, { baseN: 64, calcSecondOrder: false, seed: 0 });
    const values = Float64Array.from(demo.evaluate(design), (v) => v * 1e-160);
    const y = single(values);

    for (const method of ["pce", "shapley"] as const) {
      const res = analyzeCloud(jaxKernels, method, demo.problem, design.samples, y, 3);
      expect(res.slices[0].columns.every((c) => Array.from(c.values).every(Number.isNaN))).toBe(true);
      expect(res.warnings?.some((w) => /variance of y is too small/.test(w))).toBe(true);
    }
  });

  it("says mu and mu* are small and sigma is 0 for a Morris output near 1e-160", () => {
    const demo = demoById("linear");
    const gen = generateDesign("morris", demo.problem, { nTrajectories: 20, nLevels: 4, seed: 0 });
    const values = Float64Array.from(demo.evaluate(gen), (v) => v * 1e-160);
    const y = single(values);
    const res = analyzeGenerated(jaxKernels, gen, y);
    const [mu, muStar, sigma] = res.slices[0].columns;

    expect(Array.from(mu.values).every((v) => v !== 0 && Math.abs(v) < 1e-150)).toBe(true);
    expect(Array.from(muStar.values).every((v) => v !== 0 && Math.abs(v) < 1e-150)).toBe(true);
    expect(Array.from(sigma.values).every((v) => v === 0)).toBe(true);
    expect(res.warnings).toContain("The variance of y is too small to compute in these rows, so mu and mu* are very small and sigma is 0.");
  });

  it("keeps the constant Morris message", () => {
    const demo = demoById("linear");
    const gen = generateDesign("morris", demo.problem, { nTrajectories: 20, nLevels: 4, seed: 0 });
    const y: YData = { columns: [{ output: "y", time: 0, values: new Float64Array(gen.nRuns).fill(2) }], rowCount: gen.nRuns, label: "constant" };
    const res = analyzeGenerated(jaxKernels, gen, y);

    expect(res.warnings).toContain("y has zero variance in these rows, so the screening measures are 0.");
  });

  it("warns for a constant output in a Sobol design", () => {
    const demo = demoById("linear");
    const gen = generateDesign("sobol", demo.problem, { baseN: 64, calcSecondOrder: false, seed: 0 });
    const y: YData = { columns: [{ output: "y", time: 0, values: new Float64Array(gen.nRuns).fill(2) }], rowCount: gen.nRuns, label: "constant" };
    const res = analyzeGenerated(jaxKernels, gen, y);

    expect(res.warnings?.some((w) => /zero variance/.test(w))).toBe(true);
  });
});

describe("HSIC through analyzeCloud", () => {
  const problem = { names: ["a", "b"], marginals: [{ kind: "uniform" as const, low: 0, high: 1 }, { kind: "uniform" as const, low: 0, high: 1 }] };
  const a = Array.from({ length: 60 }, (_, i) => ((i * 37) % 60) / 60);
  const b = Array.from({ length: 60 }, (_, i) => ((i * 23 + 7) % 60) / 60);

  const run = (b: number[], y: number[]) =>
    analyzeCloud(jaxKernels, "hsic", problem, a.flatMap((v, i) => [v, b[i]]), { columns: [{ output: "y", time: 0, values: Float64Array.from(y) }], rowCount: 60, label: "" }, 3);

  it("gives R2, T and a p-value, and says nothing about ordinary rows", () => {
    const { slices: [{ columns }], settings, warnings } = run(b, a.map((v) => v * v));
    expect(columns.map((c) => c.label)).toEqual(["R2", "T", "p-value"]);
    expect(columns[0].values[0]).toBeGreaterThan(0.5);
    expect(columns[2].values[0]).toBeCloseTo(1 / 201, 6);
    expect(settings).toEqual({ permutations: 200 });
    expect(warnings).toEqual([]);
  });

  it("names an input with one value, and a variable whose values are almost equal", () => {
    const { warnings } = run(b.map(() => 0.5), a.map((v, i) => (i < 3 ? 1 : 1e-6 * v)));
    expect(warnings?.[0]).toBe("b: the same value in every row, so R2 is 0.");
    expect(warnings?.[1]).toMatch(/^y: most values are almost equal, but not exactly/);
    expect(warnings).toHaveLength(2);
  });
});

describe("HDMR through analyzeCloud", () => {
  const problem = { names: ["a", "b"], marginals: [{ kind: "uniform" as const, low: 0, high: 1 }, { kind: "uniform" as const, low: 0, high: 1 }] };

  const run = (rows: number, model: (a: number, b: number) => number) => {
    const next = splitmix32(3);
    const x = Float64Array.from({ length: 2 * rows }, () => next() / 2 ** 32);
    const values = Float64Array.from({ length: rows }, (_, i) => model(x[2 * i], x[2 * i + 1]));

    return analyzeCloud(jaxKernels, "hdmr", problem, x, { columns: [{ output: "y", time: 0, values }], rowCount: rows, label: "" }, 3);
  };

  it("gives S1, ST and the fit, and says nothing about ordinary rows", () => {
    const { slices: [{ columns: [s1, st], fit }], settings, warnings } = run(400, (a, b) => a + b + 4 * (a - 0.5) * (b - 0.5));
    expect(s1.values[0]).toBeCloseTo(0.3, 1);
    expect(st.values[0]).toBeCloseTo(0.7, 1);
    expect(fit).toMatchObject({ explainedVariance: expect.closeTo(1, 2) });
    expect(settings).toEqual({ order: 2, n_intervals: 2 });
    expect(warnings).toEqual([]);
  });

  it("names few rows, a fit that can follow the noise, and a fit that explains little", () => {
    const { warnings } = run(28, (a, b) => a + b);
    expect(warnings).toHaveLength(2);
    expect(warnings?.[0]).toBe("Below 300 rows, the numbers of HDMR may be unstable. There are 28.");
    expect(warnings?.[1]).toMatch(/^The curves and surfaces have 24 coefficients for 28 rows/);
    const poor = run(600, (a) => Math.sin(80 * a)).warnings;
    expect(poor).toHaveLength(1);
    expect(poor?.[0]).toMatch(/^The shares of all curves and surfaces add up to 0\.\d\d on y\. They leave more than half/);
  });
});

describe("VKOGA through analyzeCloud", () => {
  const side = { kind: "uniform" as const, low: 0, high: 1 };
  const problem = { names: ["a", "b"], marginals: [side, side] };

  const run = (model: (a: number, b: number) => number) => {
    const next = splitmix32(3);
    const x = Float64Array.from({ length: 200 }, () => next() / 2 ** 32);
    const values = Float64Array.from({ length: 100 }, (_, i) => model(x[2 * i], x[2 * i + 1]));

    return analyzeCloud(jaxKernels, "vkoga", problem, x, { columns: [{ output: "y", time: 0, values }], rowCount: 100, label: "" }, 3);
  };

  it("gives S1 and ST, and the error on rows that the fit has not seen", () => {
    const { slices: [{ columns: [s1, st], fit }], warnings } = run((a, b) => a + b + 4 * (a - 0.5) * (b - 0.5));
    // The variances are 1/12, 1/12 and 1/9 for the interaction.
    expect(s1.values[0]).toBeCloseTo(0.3, 2);
    expect(st.values[0]).toBeCloseTo(0.7, 2);
    expect(fit).toMatchObject({ cvRmse: expect.closeTo(0, 2), stdY: expect.closeTo(0.45, 2), gamma: expect.any(Number), ridge: expect.any(Number) });
    expect(warnings).toEqual([]);
  });

  it("warns about a fit that misses most of the output", () => {
    const { warnings } = run((a) => Math.sin(80 * a));
    expect(warnings).toHaveLength(1);
    expect(warnings?.[0]).toMatch(/^For rows that it has not seen, the error of the VKOGA fit is \d\.\d\d times the spread of y\./);
  });
});
