/** Optimal transport of several outputs together: it waits for a click, can be stopped, and says what it leaves out. */

import AxeBuilder from "@axe-core/playwright";
import { expect, file, test, toText, type Studio } from "./helpers";

/** `inputs` inputs on a regular pattern. Input 1 moves the output `a` early and input 2 late. Input 3 does nothing. */
function table(rows: number, inputs: number, outputs: string[]) {
  const head = [...Array.from({ length: inputs }, (_, j) => `x${j + 1}`), ...outputs];

  return [head, ...Array.from({ length: rows }, (_, i) => {
    const x = Array.from({ length: inputs }, (_, j) => ((i + 1) * Math.sqrt([2, 3, 5, 7, 11, 13, 17, 19, 23, 29][j])) % 1);

    return [...x, ...outputs.map((_, k) => x[0] * (outputs.length - k) + x[1] * k + 0.01 * Math.sin(i))];
  })];
}

const joint = (studio: Studio) => studio.page.getByRole("region", { name: "Table of several outputs together" });

const bar = (studio: Studio, name: string) => joint(studio).getByRole("meter", { name });

test("joint: nothing starts by itself, and both engines agree", async ({ studio, page }) => {
  await studio.open(file("t.csv", toText(table(200, 3, ["a_t1", "a_t2", "b_t1", "b_t2"]))));
  await studio.done();
  await studio.method("Optimal transport");
  await expect(joint(studio).getByRole("columnheader")).toContainText(["Input", "a at time 1", "a, all 2 times", "Both outputs, all times"]);
  await expect(joint(studio).getByRole("meter")).toHaveCount(3);
  await page.setViewportSize({ width: 1280, height: 600 });
  const link = page.getByRole("link", { name: "Several outputs together" });
  await expect(joint(studio)).not.toBeInViewport({ ratio: 0.8 });
  await link.focus();
  await page.keyboard.press("Enter");
  await expect(joint(studio)).toBeInViewport({ ratio: 0.8 });
  await page.setViewportSize({ width: 1024, height: 900 });
  const values: number[] = [];

  for (const engine of ["JAX", "Rust"]) {
    await page.getByRole("radio", { name: engine }).click();
    await studio.done();
    await studio.button("Compute indices: a, all 2 times").click();
    const first = bar(studio, "x1, a, all 2 times ot");
    await expect(first).toHaveAttribute("aria-valuetext", /noise floor 0\.\d+/);
    values.push(Number(await first.getAttribute("aria-valuenow")));

    const outside = await joint(studio).evaluate((region) =>
      [...region.querySelectorAll("th, td")].flatMap((cell) =>
        [...cell.querySelectorAll("button")].flatMap((b) => (b.getBoundingClientRect().right > cell.getBoundingClientRect().right ? [b.textContent] : []))));

    expect(outside, "no button runs into the next column").toEqual([]);
    await studio.button("Compute intervals: a, all 2 times").click();
    await expect(joint(studio)).toContainText("95% intervals (200 resamples", { timeout: 60_000 });
    await expect(first).toHaveAttribute("aria-valuetext", /95% interval/);
    // The other column still waits.
    await expect(studio.button("Compute indices: Both outputs, all times")).toBeVisible();
  }

  expect(values[0]).toBeGreaterThan(0.1);
  expect(Math.abs(values[0] - values[1])).toBeLessThan(1e-6);
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  studio.expectClean();
});

test("joint: the intervals can be stopped and started again, and long ones are not offered", async ({ studio }) => {
  await studio.open(file("wide.csv", toText(table(1000, 10, ["a_t1", "a_t2"]))));
  await studio.method("Optimal transport");
  await expect(joint(studio).getByRole("columnheader")).toContainText(["Input", "a at time 1", "a, all 2 times"]);
  await studio.button("Compute indices: a, all 2 times").click();
  await studio.button("Stop: a, all 2 times").click();
  await studio.button("Compute indices: a, all 2 times").click();
  await expect(joint(studio)).toContainText("95% intervals: not offered, because they take more than 10 minutes with this many rows and inputs.", { timeout: 90_000 });
  studio.expectClean();
});

test("joint: one output at one time has no table of several outputs", async ({ studio }) => {
  await studio.open(file("one.csv", toText(table(150, 3, ["a"]))));
  await studio.done();
  await studio.method("Optimal transport");
  await expect(joint(studio)).toHaveCount(0);
  await expect(studio.page.getByRole("link", { name: "Several outputs together" })).toHaveCount(0);
  studio.expectClean();
});
