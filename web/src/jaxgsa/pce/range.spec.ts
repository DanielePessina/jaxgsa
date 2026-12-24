import { defaultDevice, init } from "@jax-js/jax";
import { beforeAll, describe, expect, it } from "vitest";
import { analyzeShapleyPce } from "../shapley/analyze";
import { analyzePce } from "./analyze";
import { findDependentInput } from "./dependence";
import raw from "./range.golden.json";

const box = (low: number, high: number) => ({ names: ["a", "b", "c"], marginals: ["a", "b", "c"].map(() => ({ kind: "uniform", low, high }) as const) });

describe("PCE against the Python package", () => {
  beforeAll(async () => {
    await init();
    defaultDevice("wasm");
  });

  for (const want of raw.cases) {
    it(`gives the same indices when the values fill 30% of each range, order ${want.order}`, () => {
      const got = analyzeShapleyPce(box(0, 1), Float64Array.from(raw.x.flat()), Float64Array.from(raw.y), { order: want.order, diagnostics: true });

      for (const key of ["S1", "ST", "Sh"] as const) want[key].forEach((v, d) => expect(Math.abs(got[key][d] - v), `${key} ${d}`).toBeLessThan(1e-7));
      expect(got.diagnostics?.pivotShare).toBeGreaterThan(1e-9);
      expect(got.diagnostics?.ridgeSensitivity).toBeLessThan(1e-3);
    });
  }

  it("says when a ridge given by hand moves the indices", () => {
    const got = analyzePce(box(0, 1), Float64Array.from(raw.x.flat()), Float64Array.from(raw.y), { order: 5, ridge: 1e-8, diagnostics: true });
    expect(got.diagnostics?.ridgeSensitivity).toBeGreaterThan(1e-3);
  });

  it("reports the explained variance of a fit with a ridge given by hand", () => {
    const got = analyzePce(box(0, 1), Float64Array.from(raw.x.flat()), Float64Array.from(raw.y), { order: 5, ridge: 1, diagnostics: true });
    // `jaxgsa.pce.analyze(order=5, ridge=1.0).explained_variance`
    expect(got.diagnostics?.explainedVariance).toBeCloseTo(0.9941443302453575, 10);
  });

  it("gives NaN for an output with one value", () => {
    const got = analyzeShapleyPce(box(0, 1), Float64Array.from(raw.x.flat()), raw.y.map(() => 0.3), { order: 3, diagnostics: true });

    for (const key of ["S1", "ST", "Sh"] as const) expect([...got[key]]).toEqual([NaN, NaN, NaN]);
    expect([...analyzePce(box(0, 1), Float64Array.from(raw.x.flat()), raw.y.map(() => 0.3)).ST]).toEqual([NaN, NaN, NaN]);
    expect(got.diagnostics?.explainedVariance).toBeNaN();
    expect(got.diagnostics?.stdY).toBeNaN();
  });

  it("refuses rows that are too few for order 1, and accepts one more", () => {
    const fit = (n: number) => analyzePce(box(0, 1), raw.x.slice(0, n).flat(), raw.y.slice(0, n), { order: 3 });
    expect(() => fit(7)).toThrow("7 rows cannot fit even the order-1 expansion");
    expect(fit(8).order).toBe(1);
  });

  it("gives the leave-one-out error of rows that the fit interpolates", () => {
    // 10 rows and 10 terms. `jaxgsa.pce.analyze(order=2, fit_ratio=1.0)` gives these numbers.
    const x = [
      0.023643, 0.900927, -0.711681, 0.897299, -0.376337, -0.153347, 0.655405, -0.181602, 0.099187, -0.944882, 0.507026, 0.076287, -0.340537, 0.576857,
      -0.39361, -0.093004, -0.731917, -0.193774, -0.59309, -0.475373, 0.500729, -0.439182, -0.029618, 0.961474, 0.923314, 0.44958, 0.082454, -0.446218,
      -0.678696, 0.939851,
    ];

    const y = [-0.593904, 1.032771, 0.948381, -0.91088, -0.856684, -0.043111, -1.164976, -0.798172, 0.999269, -1.416476];
    const got = analyzePce(box(-1, 1), x, y, { order: 2, fitRatio: 1, diagnostics: true });
    expect(got.diagnostics?.cvRmse).toBeCloseTo(1.3823842231764425, 5);
    [0.23324040693121698, 0.1562390402718067, 0.4476246938523004].forEach((v, d) => expect(got.S1[d]).toBeCloseTo(v, 8));
  });
});

describe("inputs that cannot be told apart", () => {
  const rows = (c: (a: number, b: number, i: number) => number) =>
    Array.from({ length: 300 }, (_, i) => {
      const [a, b] = [(i * 0.618034) % 1, (i * 0.754878) % 1];

      return [a, b, c(a, b, i)];
    }).flat();

  const find = (c: (a: number, b: number, i: number) => number) => findDependentInput(Float64Array.from(rows(c)), ["a", "b", "c"]);

  it("finds a constant, a copy and a sum", () => {
    expect(find(() => 4)).toEqual({ name: "c", from: [] });
    expect(find((_, b) => b)).toEqual({ name: "c", from: ["b"] });
    expect(find((a, b) => 1 - a - b)).toEqual({ name: "c", from: ["a", "b"] });
  });

  it("accepts a copy with noise, and an input of its own", () => {
    expect(find((a, _, i) => a + 1e-4 * ((i * 0.56984) % 1))).toBeNull();
    expect(find((_a, _b, i) => (i * 0.56984) % 1)).toBeNull();
  });
});
