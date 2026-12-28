import { expect, it } from "vitest";
import { sample } from "@/jaxgsa/sobol/sample";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { drawIntervals } from "@/studio/compute";
import { analyzeCloud } from "./engine";
import { initJax, jaxKernels } from "./jaxKernels";
import type { Kernels } from "./kernels";

const side = { kind: "uniform", low: 0, high: 1 } as const;

const problem: ProblemSpec = { names: ["a", "b"], marginals: [side, side] };

const x = sample(problem, 0, { baseN: 64, calcSecondOrder: false, seed: 1, verbose: false }).samples;

const rows = x.length / 2;

const output = (name: string, slope: number) => ({ output: name, time: 0, values: Float64Array.from({ length: rows }, (_, i) => slope * x[2 * i] + x[2 * i + 1]) });

const y = { columns: [output("one", 1), output("bad", 99), output("two", 3)], rowCount: rows, label: "" };

/** Throws for a call that holds the bad output, alone or with others. */
const check = (ys: Float64Array[]) => {
  if (ys.includes(y.columns[1].values)) throw new Error("no answer");
};

const broken: Kernels = {
  ...jaxKernels,
  pawn: (p, xs, v) => (check([v]), jaxKernels.pawn(p, xs, v)),
  hdmr: (p, xs, ys) => (check(ys), jaxKernels.hdmr(p, xs, ys)),
  surrogate: (p, xs, ys, order) => (check(ys), jaxKernels.surrogate(p, xs, ys, order)),
  intervals: {
    ...jaxKernels.intervals,
    pawn: (p, xs, v, o) => (check([v]), jaxKernels.intervals.pawn(p, xs, v, o)),
    hdmr: (p, xs, ys, o) => (check(ys), jaxKernels.intervals.hdmr(p, xs, ys, o)),
    surrogate: (p, xs, ys, order, o) => (check(ys), jaxKernels.intervals.surrogate(p, xs, ys, order, o)),
  },
};

for (const method of ["pawn", "pce", "hdmr"] as const) {
  it(`${method}: an output that fails is named, and the others keep their results and intervals`, async () => {
    await initJax();
    const failed = [{ output: "bad", reason: "no answer" }];
    const found = analyzeCloud(broken, method, problem, x, y, 2);
    const whole = analyzeCloud(jaxKernels, method, problem, x, y, 2);
    expect(found.failed).toEqual(failed);
    expect(found.slices).toEqual([whole.slices[0], whole.slices[2]]);

    const drawn = drawIntervals(broken.intervals, { problem, design: null, x, y, methods: [method], order: 2 }, 20, () => {});
    expect(drawn.failed).toEqual(failed);
    expect(drawn.slices.map((s) => s.output)).toEqual(["one", "two"]);
    const bad = { ...y, columns: [y.columns[1]] };
    expect(() => analyzeCloud(broken, method, problem, x, bad, 2)).toThrow("no answer");
  });
}
