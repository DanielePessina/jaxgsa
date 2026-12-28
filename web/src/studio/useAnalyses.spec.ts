import { describe, expect, it } from "vitest";
import { expectedSeconds } from "./useAnalyses";

describe("HDMR with many inputs", () => {
  // Measured on an Apple M1 Pro.
  it.each([[40, 120, 3.4], [60, 120, 12.7], [40, 400, 7.4], [30, 1000, 11], [20, 1000, 4.4]])("the time with JAX for %i inputs and %i rows is about %d s", (inputs, rows, seconds) => {
    const ratio = expectedSeconds("hdmr", rows, inputs, 3, "jax") / seconds;
    expect(ratio).toBeGreaterThan(0.7);
    expect(ratio).toBeLessThan(1.4);
  });
});
