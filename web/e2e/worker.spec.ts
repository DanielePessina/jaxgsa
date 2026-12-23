/** The calculation runs in a worker: the page stays usable, and work can be stopped or can fail. */

import { expect, file, labTable, test, toText, type Grid } from "./helpers";

const WORKER = /analysis\.worker/;

/** The lab table with many output columns, so that one run takes a while. */
function wideTable(outputs: number): Grid {
  const [head, ...rows] = labTable(2000).map((r) => r.slice(2, 6));
  const names = Array.from({ length: outputs }, (_, i) => `Yield ${i + 1}`);

  return [[...head, ...names], ...rows.map((r) => [...r, ...names.map((_, i) => Number(r[0]) * (i + 1) + Number(r[1]) ** 2)])];
}

test("worker: the page reports progress, stays usable, and Stop ends the work", async ({ studio, page }) => {
  await studio.drop(file("wide.csv", toText(wideTable(60))));
  await page.getByLabel("Polynomial order").fill("5");
  await studio.chooseMethods(["PCE"]);
  await studio.compute.click();
  await expect(page.getByText(/output [2-9] of 60/)).toBeVisible();

  // The page answers while the worker computes.
  const wait = await page.evaluate(async () => {
    let longest = 0;
    let last = performance.now();

    for (let i = 0; i < 50; i++) {
      await new Promise((r) => setTimeout(r, 10));
      const now = performance.now();
      longest = Math.max(longest, now - last);
      last = now;
    }

    return longest;
  });

  expect(wait, "longest pause of the page, in ms").toBeLessThan(250);
  await studio.button("Stop").click();
  await expect(page.getByRole("progressbar")).toHaveCount(0);
  await expect(studio.alerts).toHaveCount(0);

  // The next run starts clean.
  await studio.chooseMethods(["Borgonovo"]);
  await studio.run();
  studio.expectClean();
});

test("worker: a crash is reported, and the next run works", async ({ studio, page }) => {
  await studio.drop(file("lab.csv", toText(labTable())));
  await studio.chooseMethods(["PCE"]);
  await page.route(WORKER, (r) => r.abort());
  await studio.compute.click();
  await expect(studio.alerts).toContainText("The calculation stopped.");
  await expect(page.getByRole("progressbar")).toHaveCount(0);
  await page.unroute(WORKER);
  await studio.run();
  await expect(studio.alerts).toHaveCount(0);
});

test("worker: a table opened while a run table is being made wins", async ({ studio, page }) => {
  await studio.button("Describe my inputs").click();
  await page.getByLabel("Start from an example").selectOption("ishigami");
  await page.getByRole("radio", { name: /^Morris/ }).check();
  await studio.button("Make the run table").click();
  const { bytes, name } = await studio.download("Excel");
  await studio.button("Start over").click();

  // Hold the worker, so the run table is still being made when the next file arrives.
  let release = () => {};

  const held = new Promise<void>((r) => (release = r));
  await page.route(WORKER, async (r) => {
    await held;
    await r.continue().catch(() => {});
  });
  const asked = page.waitForRequest(WORKER);
  await studio.drop({ name, mimeType: "application/octet-stream", buffer: bytes });
  await asked;
  await studio.drop(file("lab.csv", toText(labTable())));
  release();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("lab.csv");
  await expect(studio.summary("Outputs")).toHaveText("Yield (%)");
  await page.waitForTimeout(1500);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("lab.csv");
});

test("worker: a table dropped while its study is being made waits for the study", async ({ studio, page }) => {
  await studio.button("Describe my inputs").click();
  await page.getByLabel("Start from an example").selectOption("ishigami");
  await page.getByRole("radio", { name: /^Morris/ }).check();
  await studio.button("Make the run table").click();
  const { bytes } = await studio.download("CSV");
  await page.reload();

  await page.route(WORKER, async (r) => {
    await new Promise((done) => setTimeout(done, 800));
    await r.continue();
  });
  await studio.button("Continue the Morris study (3 inputs)").click();
  await studio.drop(file("back.csv", bytes));
  await expect(page.getByText(/Morris study: 3 inputs/)).toBeVisible();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("back.csv");
});
