/** Both engines against the Python package, where a wrong rule for the ridge or for the output shows. */

import { readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { initBlood } from "../../../engines/blood/web/src/index";
import raw from "@/jaxgsa/pce/range.golden.json";
import { bloodKernels } from "./bloodKernels";
import { initJax, jaxKernels } from "./jaxKernels";

const side = { kind: "uniform", low: 0, high: 1 } as const;

const problem = { names: ["a", "b", "c"], marginals: [side, side, side] };

const x = Float64Array.from(raw.x.flat());

const y = Float64Array.from(raw.y);

beforeAll(async () => {
  await initJax();
  await initBlood(readFileSync(new URL("../../../engines/blood/web/wasm/jaxgsa_blood.wasm", import.meta.url)));
});

describe.each([["JAX", jaxKernels], ["Blood", bloodKernels]] as const)("%s", (_, kernels) => {
  it.each(raw.cases)("gives the PCE indices of Python when the values fill 30% of each range, order $order", (want) => {
    const [got] = kernels.surrogate(problem, x, [y], want.order);

    for (const key of ["S1", "ST", "Sh"] as const) want[key].forEach((v, d) => expect(Math.abs(got[key][d] - v), `${key} ${d}`).toBeLessThan(1e-7));
    expect(got.diagnostics?.pivotShare).toBeGreaterThan(1e-9);
    expect(got.diagnostics?.ridgeSensitivity).toBeLessThan(1e-3);
  });

  it("puts the PCE intervals of that table around the indices", () => {
    const [want] = kernels.surrogate(problem, x, [y], 5);
    const [{ conf, weakDraws }] = kernels.intervals.surrogate(problem, x, [y], 5, { resamples: 200, seed: 0 });

    for (const key of ["S1", "ST"] as const) {
      want[key].forEach((v, d) => {
        expect(conf[key].low[d], `${key} ${d}`).toBeLessThanOrEqual(v);
        expect(conf[key].high[d], `${key} ${d}`).toBeGreaterThanOrEqual(v);
        expect(conf[key].high[d] - conf[key].low[d], `${key} ${d}`).toBeLessThan(0.2);
      });
    }

    expect(weakDraws).toBe(0);
  });

  it("counts the resamples with too few different rows", () => {
    // 35 terms, and 70 rows that repeat 36.
    const few = Array.from({ length: 70 }, (_v, i) => (i < 36 ? i : i % 3));
    const fewX = Float64Array.from(few.flatMap((i) => raw.x[i]));
    const [{ weakDraws }] = kernels.intervals.surrogate(problem, fewX, [Float64Array.from(few, (i) => raw.y[i])], 4, { resamples: 20, seed: 0 });
    // About 1 resample in 100 holds 35 different rows, which is enough.
    expect(weakDraws).toBeGreaterThanOrEqual(17);
  });

  it("refuses inputs that cannot be told apart", () => {
    expect(() => kernels.surrogate(problem, x.map((v, i) => (i % 3 === 2 ? x[i - 1] : v)), [y], 3)).toThrow(/linear combination|same/);
  });

  it("refuses an output with few values in Borgonovo", () => {
    expect(() => kernels.borgonovo(problem, x, y.map((_v, i) => i % 3))).toThrow("borgonovo: the output takes only 3 distinct values");
  });
});
