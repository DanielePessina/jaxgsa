import { beforeAll, describe, expect, it } from "vitest";
import { init, defaultDevice } from "@jax-js/jax";
import { loadBorgonovoGolden, loadKucherenkoGolden, loadMorrisGolden, loadSobolGolden } from "@/goldens";
import { bootstrap, countRows, type Interval } from "./bootstrap";
import { analyzeBorgonovo } from "./borgonovo/analyze";
import { bootstrapBorgonovo } from "./borgonovo/bootstrap";
import raw from "./intervals.golden.json";
import { bootstrapKucherenko } from "./kucherenko/bootstrap";
import { bootstrapMorris } from "./morris/bootstrap";
import { analyzePawn } from "./pawn/analyze";
import { bootstrapPawn } from "./pawn/bootstrap";
import { analyzePce } from "./pce/analyze";
import { bootstrapSurrogate } from "./pce/bootstrap";
import type { ProblemSpec } from "./sampling";
import { bootstrapSobol } from "./sobol/bootstrap";

const side = { kind: "uniform", low: -Math.PI, high: Math.PI } as const;

const problem: ProblemSpec = { names: ["x1", "x2", "x3"], marginals: [side, side, side] };

const cloud = loadBorgonovoGolden();

const x = Float64Array.from(cloud.x.flat());

const y = Float64Array.from(cloud.y);

const n = y.length;

const options = { resamples: 2000, seed: 1 };

/** Both ends of every interval lie within a share of the width that Python found. */
function agrees(got: Record<string, Interval>, want: Record<string, number[][]>, share = 0.12) {
  for (const [index, [low, high]] of Object.entries(want)) {
    for (let d = 0; d < 3; d++) {
      const width = high[d] - low[d];
      expect(Math.abs(got[index].low[d] - low[d]), `${index} low ${d}`).toBeLessThan(share * width + 1e-9);
      expect(Math.abs(got[index].high[d] - high[d]), `${index} high ${d}`).toBeLessThan(share * width + 1e-9);
    }
  }
}

describe("bootstrap", () => {
  it("reads the percentiles as numpy does, and leaves out and counts NaN draws", () => {
    const values = [5, NaN, 1, 3, 2, 4];
    let r = 0;
    const got = bootstrap(["a"], 2, 2, { resamples: 6, seed: 0, level: 0.5 }, () => ({ a: Float64Array.of(values[r++], NaN) }));

    expect([...got.conf.a.low]).toEqual([2, NaN]);
    expect([...got.conf.a.high]).toEqual([4, NaN]);
    expect(got.droppedDraws).toBe(1);
  });

  it("draws every row equally often, and the same rows for the same seed", () => {
    const seen = new Float64Array(10);
    const first: number[] = [];

    for (let run = 0; run < 2; run++) {
      bootstrap(["a"], 10, 1, { resamples: 5000, seed: 7 }, (rows) => {
        if (run === 0) countRows(rows, 10).forEach((c, i) => (seen[i] += c));
        first.push(rows[0]);

        return { a: Float64Array.of(0) };
      });
    }

    for (const c of seen) expect(Math.abs(c - 5000)).toBeLessThan(350);
    expect(first.slice(0, 5000)).toEqual(first.slice(5000));
  });
});

describe("intervals against the Python package", () => {
  beforeAll(async () => {
    await init();
    defaultDevice("wasm");
  });

  it("sobol", () => agrees(bootstrapSobol(Float64Array.from(loadSobolGolden().y), 3, undefined, options).conf, raw.conf.sobol));

  it("kucherenko", () => agrees(bootstrapKucherenko(Float64Array.from(loadKucherenkoGolden().y), 3, options).conf, raw.conf.kucherenko));

  it("morris", () => {
    // The effects have few distinct values, so the ends jump from one to the next.
    const { design, y: runs } = loadMorrisGolden();

    const got = bootstrapMorris(
      // SAFETY: the bootstrap reads only these parts of a design.
      {
        nTrajectories: design.n_trajectories,
        nParams: 3,
        expandedToUnique: Int32Array.from(design.expanded_to_unique),
        eeIdxAfter: Int32Array.from(design.ee_idx_after.flat()),
        eeIdxBefore: Int32Array.from(design.ee_idx_before.flat()),
        eeDelta: Float64Array.from(design.ee_delta.flat()),
      } as Parameters<typeof bootstrapMorris>[0],
      Float64Array.from(runs),
      options,
    );

    agrees(got.conf, raw.conf.morris, 0.4);
  });

  it("borgonovo", () => agrees(bootstrapBorgonovo(problem, x, y, options).conf, raw.conf.borgonovo));

  it("pawn", () => agrees(bootstrapPawn(problem, x, y, options).conf, raw.conf.pawn));

  it("pce and shapley", () => {
    const [got] = bootstrapSurrogate(problem, x, [y], 5, options);
    agrees(got.conf, { ...raw.conf.pce, ...raw.conf.shapley });
  }, 20_000);
});

describe("one draw is the analysis of the drawn rows", () => {
  const rows = Int32Array.from({ length: n }, (_, i) => (i * i * 7 + 3 * i) % n);
  // The output grid comes from the full sample, so both ends of the range must be drawn.
  rows[0] = y.indexOf(Math.min(...y));
  rows[1] = y.indexOf(Math.max(...y));
  const drawnX = Float64Array.from({ length: n * 3 }, (_, i) => x[rows[Math.floor(i / 3)] * 3 + (i % 3)]);
  const drawnY = Float64Array.from(rows, (i) => y[i]);
  const one = { resamples: 1, seed: 0, rows: () => rows };

  const close = (got: Float64Array, want: ArrayLike<number>, tolerance: number) => {
    for (let d = 0; d < 3; d++) expect(Math.abs(got[d] - want[d])).toBeLessThan(tolerance);
  };

  it("borgonovo", () => {
    const want = analyzeBorgonovo(problem, drawnX, drawnY);
    const { conf } = bootstrapBorgonovo(problem, x, y, one);
    close(conf.delta.low, want.delta, 1e-10);
    close(conf.S1.low, want.S1, 1e-10);
  });

  // One input of 5 levels, and an output with ties.
  const stepped = x.map((v, i) => (i % 3 === 0 ? Math.round(v) : v));
  const ties = y.map((v) => Math.round(v * 4) / 4);
  const pick = (own: Int32Array) => [Float64Array.from({ length: n * 3 }, (_, i) => stepped[own[Math.floor(i / 3)] * 3 + (i % 3)]), Float64Array.from(own, (i) => ties[i])] as const;

  it("borgonovo, with equal values", () => {
    const own = rows.slice();
    own[2] = ties.indexOf(Math.min(...ties));
    own[3] = ties.indexOf(Math.max(...ties));
    const { conf } = bootstrapBorgonovo(problem, stepped, ties, { ...one, rows: () => own });
    close(conf.delta.low, analyzeBorgonovo(problem, ...pick(own)).delta, 1e-10);
  });

  it("pawn, with equal values: two draws lie as far apart as their analyses", () => {
    // The draws are moved to the point estimate, so only their distance shows.
    const other = Int32Array.from({ length: n }, (_, i) => (i * 11 + 5) % Math.floor(n / 2));
    const { conf } = bootstrapPawn(problem, stepped, ties, { resamples: 2, seed: 0, rows: (r) => (r === 0 ? rows : other) });
    const [a, b] = [rows, other].map((own) => analyzePawn(problem, ...pick(own)).pawn);
    close(conf.pawn.high.map((v, d) => v - conf.pawn.low[d]), a.map((v, d) => 0.95 * Math.abs(v - b[d])), 1e-12);
    expect(Math.max(...a.map((v, d) => Math.abs(v - b[d])))).toBeGreaterThan(0.01);
  });

  it("pce, for two outputs at once", async () => {
    await init();
    defaultDevice("wasm");
    const [first, second] = bootstrapSurrogate(problem, x, [y, y.map((v) => -3 * v + 2)], 5, one);
    const want = analyzePce(problem, drawnX, drawnY, { order: 5 });
    close(first.conf.S1.low, want.S1, 1e-10);
    close(first.conf.ST.low, want.ST, 1e-10);
    close(second.conf.S1.low, want.S1, 1e-10);
    expect(first.weakDraws).toBe(0);
  });

  it("pce, when the values fill a small part of the ranges", async () => {
    await init();
    defaultDevice("wasm");
    // The same rows, in ranges that are ten times as wide.
    const wide = { kind: "uniform", low: -Math.PI, high: 19 * Math.PI } as const;
    const narrow: ProblemSpec = { names: problem.names, marginals: [wide, wide, wide] };
    const [got] = bootstrapSurrogate(narrow, x, [y], 5, one);
    const want = analyzePce(narrow, drawnX, drawnY, { order: 5 });
    close(got.conf.S1.low, want.S1, 1e-7);
    close(got.conf.ST.low, want.ST, 1e-7);
  });

  it("pce, with fewer different rows than terms: a finite result that counts as weak", async () => {
    await init();
    defaultDevice("wasm");
    const few = Int32Array.from({ length: n }, (_, i) => i % 40);
    const [got] = bootstrapSurrogate(problem, x, [y], 5, { ...one, rows: () => few });
    expect([...got.conf.ST.low].every(Number.isFinite)).toBe(true);
    expect(got.weakDraws).toBe(1);
  });
});

it("equal outputs give no PCE interval, and count no lost draws", async () => {
  await init();
  defaultDevice("wasm");
  const [got] = bootstrapSurrogate(problem, x, [new Float64Array(n).fill(3)], 2, { resamples: 5, seed: 0 });
  expect([...got.conf.S1.low]).toEqual([NaN, NaN, NaN]);
  expect(got.droppedDraws).toBe(0);
});
