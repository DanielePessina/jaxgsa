/** Both engines, where a wrong rule for the ridge or for the output shows. Most answers come from the Python package. */

import { readFileSync } from "node:fs";
import { beforeAll, describe, expect, it } from "vitest";
import { RANGE } from "@/goldens";
import { initRust } from "../../../engines/rust/web/src/index";
import { initJax, jaxKernels } from "./jaxKernels";
import { rustKernels } from "./rustKernels";

const side = { kind: "uniform", low: 0, high: 1 } as const;

const problem = { names: ["a", "b", "c"], marginals: [side, side, side] };

const x = Float64Array.from(RANGE.x.flat());

const y = Float64Array.from(RANGE.y);

beforeAll(async () => {
  await initJax();
  await initRust(readFileSync(new URL("../../../engines/rust/web/wasm/jaxgsa_rust.wasm", import.meta.url)));
});

describe.each([["JAX", jaxKernels], ["Rust", rustKernels]] as const)("%s", (_, kernels) => {
  it.each(RANGE.cases)("gives the PCE indices of Python when the values fill 30% of each range, order $order", (want) => {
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
    const fewX = Float64Array.from(few.flatMap((i) => RANGE.x[i]));
    const [{ weakDraws }] = kernels.intervals.surrogate(problem, fewX, [Float64Array.from(few, (i) => RANGE.y[i])], 4, { resamples: 20, seed: 0 });
    // About 1 resample in 100 holds 35 different rows, which is enough.
    expect(weakDraws).toBeGreaterThanOrEqual(17);
  });

  it("refuses inputs that cannot be told apart", () => {
    expect(() => kernels.surrogate(problem, x.map((v, i) => (i % 3 === 2 ? x[i - 1] : v)), [y], 3)).toThrow(/linear combination|same/);
  });

  // Expected values from Python (`uv run`) for 800 rows of
  // y = scale * (sin(3a) + b^2 + 0.2 a c), with
  // x[i] = (i * 0.7548776662 + floor(i / 3) * 0.5698402909) % 1.
  const python = { delta: [0.5214458990523333, 0.6109408395471287, 0.5179542890891805], S1: [0.2061442232018517, 0.7064977264125042, 0.2564852930528481] };
  const zero = { delta: [0, 0, 0], S1: [0, 0, 0] };

  const scales: [string, number, typeof python][] = [
    ["1", 1, python],
    ["1e-30", 1e-30, python],
    ["1e-150", 1e-150, python],
    ["1e-160", 1e-160, zero],
    ["1e-200", 1e-200, zero],
    ["1e200", 1e200, python],
  ];

  const xs = Float64Array.from({ length: 800 * 3 }, (_, i) => (i * 0.7548776662 + Math.floor(i / 3) * 0.5698402909) % 1);
  const base = Float64Array.from({ length: 800 }, (_, r) => Math.sin(3 * xs[3 * r]) + xs[3 * r + 1] ** 2 + 0.2 * xs[3 * r] * xs[3 * r + 2]);
  const options = { resamples: 20, seed: 0 };

  it.each(scales)("matches Python at output scale %s", (_label, factor, want) => {
    const got = kernels.borgonovo(problem, xs, base.map((v) => v * factor));

    for (const key of ["delta", "S1"] as const) {
      want[key].forEach((value, d) => {
        if (value === 0) expect(got[key][d], `${key}[${d}] at ${factor}`).toBe(0);
        else expect(Math.abs(got[key][d] - value), `${key}[${d}] at ${factor}`).toBeLessThanOrEqual(1e-4 * Math.max(1, Math.abs(value)));
      });
    }
  });

  it.each(scales)("keeps the Borgonovo intervals at output scale %s", (_label, factor, want) => {
    const scaled = base.map((v) => v * factor);
    const got = kernels.intervals.borgonovo(problem, xs, scaled, options).conf;

    if (want.delta[0] === 0) {
      for (const key of ["delta", "S1"] as const) {
        for (const end of ["low", "high"] as const) expect([...got[key][end]], `${key} ${end} at ${factor}`).toEqual([0, 0, 0]);
      }

      return;
    }

    const usual = kernels.intervals.borgonovo(problem, xs, base, options).conf;

    for (const key of ["delta", "S1"] as const) {
      for (const end of ["low", "high"] as const) {
        usual[key][end].forEach((value, d) => {
          expect(Math.abs(got[key][end][d] - value), `${key} ${end}[${d}] at ${factor}`).toBeLessThanOrEqual(1e-4 * Math.max(1, Math.abs(value)));
        });
      }
    }
  });

  it.each([["0.1", 0.1], ["1e300", 1e300]] as const)("gives zero for a constant output of %s", (_label, value) => {
    const y = new Float64Array(800).fill(value);
    const got = kernels.borgonovo(problem, xs, y);
    const intervals = kernels.intervals.borgonovo(problem, xs, y, options).conf;

    expect([...got.delta]).toEqual([0, 0, 0]);
    expect([...got.S1]).toEqual([0, 0, 0]);

    for (const key of ["delta", "S1"] as const) {
      for (const end of ["low", "high"] as const) expect([...intervals[key][end]]).toEqual([0, 0, 0]);
    }
  });

  it("keeps the Morris measures of an input beside another with very large effects", () => {
    // Four paths. The first step moves b, with the effects 1, 2, 3 and 5. The second moves a.
    const paths = [1, 2, 3, 5];

    const design = {
      samples: new Float64Array(24), nParams: 2, nTrajectories: 4, nLevels: 4, nExpanded: 12,
      expandedToUnique: Int32Array.from({ length: 12 }, (_, i) => i),
      eeIdxAfter: Int32Array.from(paths.flatMap((_, t) => [3 * t + 2, 3 * t + 1])),
      eeIdxBefore: Int32Array.from(paths.flatMap((_, t) => [3 * t + 1, 3 * t])),
      eeDelta: new Float64Array(8).fill(1),
    };

    const outputs = (a: number) => Float64Array.from(paths.flatMap((b, t) => [0, b, b + a * (t + 1)]));
    const { mu, mu_star, sigma } = kernels.morris(design, outputs(1e200));
    const close = (got: number, want: number) => expect(got / want).toBeCloseTo(1, 9);
    close(mu[0], 2.5e200);
    close(sigma[0], 1.2909944487358056e200);
    close(mu[1], 2.75);
    close(mu_star[1], 2.75);
    close(sigma[1], 1.707825127659933);

    const draws = (a: number) => kernels.intervals.morris(design, outputs(a), { resamples: 200, seed: 0 }).conf.sigma;
    const [got, usual] = [draws(1e200), draws(1)];
    close(got.high[1], usual.high[1]);
    close(got.high[0] / 1e200, usual.high[0]);
  });

  it("refuses an output with few values in Borgonovo", () => {
    expect(() => kernels.borgonovo(problem, x, y.map((_v, i) => i % 3))).toThrow("borgonovo: the output takes only 3 distinct values");
  });
});
