import { expect, it } from "vitest";
import { kernelIndices } from "../../../../engines/rust/web/src/kernelSurrogate";

/** S1 and ST of a surface over two inputs, from the middles of 200 by 200 cells. */
function onGrid(centres: number[][], heights: number[], gamma: number) {
  const n = 200;
  const at = Array.from({ length: n }, (_, i) => (i + 0.5) / n);
  const surface = at.map((u) => at.map((v) => heights.reduce((sum, a, c) => sum + a * Math.exp(-gamma * ((u - centres[0][c]) ** 2 + (v - centres[1][c]) ** 2)), 0)));
  const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / n;
  const variance = (values: number[]) => mean(values.map((v) => (v - mean(values)) ** 2));
  const turned = at.map((_, i) => surface.map((row) => row[i]));
  const [alone, within] = [surface, turned].map((rows) => [variance(rows.map(mean)), mean(rows.map(variance))]);
  const total = alone[0] + alone[1];

  return { S1: [alone[0] / total, within[0] / total], ST: [within[1] / total, alone[1] / total] };
}

const steep = 1e6;

for (const { name, centres, heights, gamma } of [
  { name: "narrow bumps", centres: [[0.2, 0.7, 0.9], [0.8, 0.3, 0.6]], heights: [1, -2, 1.5], gamma: 12 },
  // Far higher than their sum, which is close to a product of both inputs.
  { name: "wide bumps that nearly cancel", centres: [[0.401, 0.401, 0.4, 0.4], [0.701, 0.7, 0.701, 0.7]], heights: [steep, -steep, -steep, steep], gamma: 0.3 },
]) {
  it(`kernelIndices: ${name} have the S1 and ST of a dense grid`, () => {
    const found = kernelIndices(Float64Array.from(centres.flat()), Float64Array.from(heights), gamma);
    const want = onGrid(centres, heights, gamma);

    for (const key of ["S1", "ST"] as const) found[key].forEach((v, j) => expect(v, `${key} of input ${j}`).toBeCloseTo(want[key][j], 3));
  });
}
