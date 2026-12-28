/** The 95% intervals: they follow the results, on the page and in the files. */

import { expect, test, type Studio } from "./helpers";

/** The export as records, once the intervals of every method are there. */
async function exported(studio: Studio): Promise<Record<string, string>[]> {
  let rows: Record<string, string>[] = [];

  await expect(async () => {
    const { bytes } = await studio.export("CSV");
    const [head, ...lines] = bytes.toString("utf8").replace("\uFEFF", "").trim().split("\r\n").map((l) => l.split(","));
    // The noise floor is one number without an interval.
    rows = lines.map((l) => Object.fromEntries(head.map((h, i) => [h, l[i]]))).filter((r) => r.index !== "noise floor");
    expect(rows.every((r) => r.low !== "" && r.high !== "")).toBe(true);
  }).toPass({ timeout: 40_000 });

  return rows;
}

async function use(studio: Studio, engine: string): Promise<void> {
  await studio.page.getByRole("radio", { name: engine }).click();
  await studio.done();
}

test("intervals: both engines give an interval for every index, and they agree", async ({ studio, page }) => {
  await studio.done();
  await expect(studio.grid.getByRole("meter", { name: "Temperature (°C), PCE ST" })).toHaveAttribute("aria-valuetext", /95% interval 0\.\d+ to 0\.\d+/, { timeout: 30_000 });
  await studio.method("PCE");
  await expect(page.getByText("95% intervals (1,000 resamples")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("columnheader", { name: "ST 95% interval" })).toBeVisible();
  const jax = await exported(studio);
  await use(studio, "Rust");
  const rust = await exported(studio);
  expect(rust).toHaveLength(jax.length);

  for (const [i, a] of jax.entries()) {
    const b = rust[i];
    const width = Number(a.high) - Number(a.low);
    const what = `${a.method} ${a.index} ${a.input}`;
    expect(width, what).toBeGreaterThan(0);
    expect(Math.abs(Number(a.low) - Number(b.low)), `${what} low`).toBeLessThan(0.25 * width);
    expect(Math.abs(Number(a.high) - Number(b.high)), `${what} high`).toBeLessThan(0.25 * width);
  }

  studio.expectClean();
});

for (const method of ["Sobol", "Morris", "Kucherenko", "eFAST"]) {
  test(`intervals: a ${method} sampling design`, async ({ studio, page }) => {
    await studio.button("Generate a sampling design").click();
    await studio.choose("Fill in an example", "Reactor");
    await page.getByRole("radio", { name: method }).check();
    await studio.button("Generate the design").click();
    await studio.button(/Fill in the/).click();
    await studio.done();
    await studio.method(method);

    if (method === "eFAST") {
      await expect(page.getByText("eFAST has no interval")).toBeVisible();
      await expect(page.getByRole("columnheader", { name: "95% interval" })).toHaveCount(0);
    } else {
      await expect(page.getByText("95% intervals (1,000 resamples")).toBeVisible({ timeout: 30_000 });
      await expect(page.getByRole("columnheader", { name: "95% interval" })).not.toHaveCount(0);
      await page.setViewportSize({ width: 1440, height: 900 });
      const table = page.getByRole("region", { name: `Values of ${method}` });
      expect(await table.evaluate((e) => e.scrollWidth - e.clientWidth), "all columns fit in a laptop window").toBeLessThanOrEqual(0);
    }
  });
}

test("intervals: the number of resamples is a setting, and a wrong one says so", async ({ studio, page }) => {
  await studio.done();
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const box = page.getByLabel("Resamples for the intervals");
  await box.fill("20");
  await expect(page.getByText("Enter a whole number from 100 to 10,000.")).toBeVisible();
  await box.fill("300");
  await studio.closePopover();
  await studio.method("PCE");
  await expect(page.getByText("95% intervals (300 resamples")).toBeVisible({ timeout: 30_000 });
});

test("intervals: slow ones wait for a click, count, and stop", async ({ studio, page }) => {
  await use(studio, "Rust");
  let seed = 7;
  const next = () => (seed = (seed * 48271) % 2147483647) / 2147483647;

  const rows = Array.from({ length: 2000 }, () => {
    const x = Array.from({ length: 15 }, next);

    return [...x, x.reduce((a, v, j) => a + v * (15 - j), 0)].map((v) => v.toFixed(4)).join(",");
  });

  const text = [[...Array.from({ length: 15 }, (_, i) => `in${i + 1}`), "Yield"].join(","), ...rows].join("\n");
  await studio.open({ name: "wide.csv", mimeType: "text/csv", buffer: Buffer.from(text) });
  await studio.done();
  await studio.method("PCE");
  await expect(page.getByText(/intervals take about \d+ (?:seconds|minutes?)/)).toBeVisible();
  await expect(studio.button("Compute the intervals"), "in view without scrolling").toBeInViewport({ ratio: 1 });
  await studio.button("Compute the intervals").click();
  await expect(page.getByText(/Computing the 95% intervals, [1-9]\d*%/)).toBeVisible({ timeout: 30_000 });
  await studio.button("Stop").click();
  await expect(studio.button("Compute the intervals")).toBeVisible();

  // The files say that these intervals are missing.
  await studio.button("Export").click();
  await expect(page.getByText("Some intervals are not ready. They stay empty in the files.")).toBeVisible();
  await page.keyboard.press("Escape");

  // The grid offers the same.
  await studio.allMethods();
  await studio.grid.getByRole("button", { name: "PCE: add the 95% intervals" }).click();
  await expect(studio.grid).toContainText(/Intervals [1-9]\d*%/, { timeout: 30_000 });
  await studio.grid.getByRole("button", { name: "Stop the intervals of PCE" }).click();
  await expect(studio.grid.getByRole("button", { name: "PCE: add the 95% intervals" })).toBeVisible();
});
