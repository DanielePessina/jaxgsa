import { describe, expect, it } from "vitest";
import { engineLimit, expectedSeconds } from "./useAnalyses";

describe("HDMR with many inputs", () => {
  const limit = (rows: number, inputs: number, engine: "jax" | "rust") => engineLimit("hdmr", rows, inputs, expectedSeconds("hdmr", rows, inputs, 3, engine), engine);

  // Measured on an Apple M1 Pro.
  it.each([[40, 120, 3.4], [60, 120, 12.7], [40, 400, 7.4], [30, 1000, 11], [20, 1000, 4.4]])("the time with JAX for %i inputs and %i rows is about %d s", (inputs, rows, seconds) => {
    const ratio = expectedSeconds("hdmr", rows, inputs, 3, "jax") / seconds;
    expect(ratio).toBeGreaterThan(0.7);
    expect(ratio).toBeLessThan(1.4);
  });

  it("is left out when it needs too much memory", () => {
    expect(limit(3000, 100, "jax")).toBe("it fits a surface for each pair of inputs, and that would take about 5.2 GB of memory for 100 inputs and 3,000 rows");
    expect(limit(10875, 30, "rust")).toBeNull();
    expect(limit(120, 60, "jax")).toBeNull();
  });
});
