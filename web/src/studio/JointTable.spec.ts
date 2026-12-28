import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Unsolved } from "./JointTable";

const text = (indices: number, intervals: number) => {
  const result = { columns: [], solves: 125, unsolved: indices, milliseconds: 1 };
  const drawn = { conf: {}, resamples: 200, droppedDraws: 0, solves: 20_100, unsolved: intervals, milliseconds: 1 };

  return renderToStaticMarkup(createElement(Unsolved, { column: { title: "Both outputs", result, drawn } }));
};

describe("Unsolved", () => {
  it("counts the solves that stopped, for the indices and the intervals", () => {
    expect(text(3, 1200)).toContain("Both outputs: 3 of 125 solves for the indices and 1,200 of 20,100 solves for the intervals stopped before the tolerance was reached.");
  });

  it("names only the numbers that have such solves", () => {
    expect(text(3, 0)).toContain("Both outputs: 3 of 125 solves for the indices stopped");
    expect(text(0, 4)).toContain("Both outputs: 4 of 20,100 solves for the intervals stopped");
  });

  it("says nothing when every solve converged", () => {
    expect(text(0, 0)).toBe("");
  });
});
