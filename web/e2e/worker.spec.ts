/** The calculation runs in workers: the page stays usable, and work can be stopped or can fail. */

import { expect, file, labTable, seededRandom, test, toText, type Grid } from "./helpers";

const WORKER = /analysis\.worker/;

/** A table whose polynomial fit is slow enough to wait for a click. */
function slowTable(): Grid {
  const random = seededRandom(3);

  const rows = Array.from({ length: 10_000 }, () => {
    const x = Array.from({ length: 15 }, () => Number(random().toFixed(4)));

    return [...x, Number((x[0] + x[1] * x[2]).toFixed(5))];
  });

  return [[...Array.from({ length: 15 }, (_, i) => `p${i + 1}`), "Yield"], ...rows];
}

test("worker: a slow method waits for a click, the page stays usable, and Stop ends it", async ({ studio, page }) => {
  await studio.open(file("slow.csv", toText(slowTable())));
  await studio.done();
  // The first method with numbers sorts the grid.
  await expect(studio.grid.locator('th[aria-sort="descending"]')).toContainText("Borgonovo");
  await expect(page.getByText("Dots: 5,000 of 10,000 rows")).toBeVisible();
  await studio.method("PCE");
  await studio.button("Compute PCE").click();
  await expect(studio.button("Stop PCE")).toBeVisible();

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
  await studio.button("Stop PCE").click();
  await expect(studio.button("Compute PCE")).toBeVisible();
  await expect(studio.alerts).toHaveCount(0);
  studio.expectClean();
});

/** A table whose 25 outputs together need more than 60 s, so only the on-screen chunk starts. */
function manyOutputs(): Grid {
  const random = seededRandom(5);
  const inputs = 15;
  const outputs = 25;

  const rows = Array.from({ length: 1700 }, () => {
    const x = Array.from({ length: inputs }, () => Number(random().toFixed(4)));
    const y = Array.from({ length: outputs }, (_, i) => Number((Math.sin((i + 1) * x[0]) + (i + 1) * x[1] ** 2 + x[2] ** (2 + (i % 2))).toFixed(6)));

    return [...x, ...y];
  });

  return [[...Array.from({ length: inputs }, (_, i) => `p${i + 1}`), ...Array.from({ length: outputs }, (_, i) => `y${i + 1}`)], ...rows];
}

declare global {
  interface Window {
    pceRuns: string[][];
    failPce: boolean;
  }
}

test("worker: Compute all outputs goes on to the outputs that wait when a computed part has a failed output", async ({ studio, page }) => {
  await page.evaluate(() => {
    const Real = window.Worker;
    const runs: string[][] = [];
    window.pceRuns = runs;
    window.Worker = class extends Real {
      override postMessage(message: { kind: string; job?: { methods?: string[]; y?: { columns: { output: string; values: Float64Array }[] } } }, ...rest: Transferable[]) {
        if (message.kind === "run" && message.job?.methods?.includes("pce") && message.job.y) {
          const columns = message.job.y.columns;
          runs.push(columns.map((c) => c.output));
          message = {
            ...message,
            job: { ...message.job, y: { ...message.job.y, columns: columns.map((c) => (c.output === "y2" ? { ...c, values: c.values.slice(1) } : c)) } },
          };
        }

        super.postMessage(message, ...rest);
      }
    };
  });

  await studio.open(file("many.csv", toText(manyOutputs())));
  await studio.done();
  await studio.method("PCE");
  await expect(page.getByText("1 of 25 outputs are computed")).toBeVisible();

  await page.evaluate(() => {
    window.pceRuns.length = 0;
  });
  await studio.button("Compute all outputs").click();
  await expect.poll(() => page.evaluate(() => window.pceRuns.flat())).toContain("y3");
  const asked = await page.evaluate(() => window.pceRuns.flat());
  expect(asked).not.toContain("y1");
  expect(asked).not.toContain("y2");
});

test("worker: Try again repeats only the failed part", async ({ studio, page }) => {
  await page.evaluate(() => {
    const Real = window.Worker;
    const runs: string[][] = [];
    window.pceRuns = runs;
    window.failPce = true;
    window.Worker = class extends Real {
      override postMessage(message: { kind: string; job?: { methods?: string[]; y?: { columns: { output: string; values: Float64Array }[] } } }, ...rest: Transferable[]) {
        if (message.kind === "run" && message.job?.methods?.includes("pce") && message.job.y) {
          const columns = message.job.y.columns;
          runs.push(columns.map((c) => c.output));

          if (window.failPce) {
            message = {
              ...message,
              job: { ...message.job, y: { ...message.job.y, columns: columns.map((c) => (c.output === "y1" ? { ...c, values: c.values.slice(1) } : c)) } },
            };
          }
        }

        super.postMessage(message, ...rest);
      }
    };
  });

  await studio.open(file("many.csv", toText(manyOutputs())));
  await studio.done();
  await studio.method("PCE");
  await expect(page.getByText(/PCE has no result for y1/)).toBeVisible();

  await page.evaluate(() => {
    window.failPce = false;
    window.pceRuns.length = 0;
  });
  await studio.button("Try again").click();
  await expect.poll(() => page.evaluate(() => window.pceRuns.flat())).toContain("y1");
  const asked = await page.evaluate(() => window.pceRuns.flat());
  expect(asked).toContain("y1");
  expect(asked).not.toContain("y3");
});

test("worker: a crash is reported, and trying again works", async ({ studio, page }) => {
  await studio.done();
  await page.route(WORKER, (r) => r.abort());
  await studio.open(file("lab.csv", toText(labTable())));
  await expect(studio.alerts.first()).toContainText("The calculation stopped.");
  await page.unroute(WORKER);

  // From the grid, and from the page of a method.
  await studio.grid.getByRole("button", { name: "Try again" }).first().click();

  for (const name of ["Borgonovo", "PAWN"]) {
    await studio.method(name);
    await studio.button("Try again").click();
  }

  await studio.done();
  await expect(studio.alerts).toHaveCount(0);
});

test("worker: an edit starts again, and only the last one counts", async ({ studio, page }) => {
  await studio.open(file("lab.csv", toText(labTable())));
  await studio.done();
  await studio.column("pH");

  for (const low of ["5", "4", "3"]) await page.getByLabel("Lowest value").fill(low);
  await studio.closePopover();
  const last = await studio.results();
  await studio.open(file("again.csv", toText(labTable())));
  await expect(studio.header("pH")).toContainText("3 to");
  expect(await studio.results()).toEqual(last);
});

test("worker: a table opened while a sampling design is being made wins", async ({ studio, page }) => {
  await studio.done();

  // Hold the worker, so the sampling design is still being made when the file arrives.
  let release = () => {};

  const held = new Promise<void>((r) => (release = r));
  await page.route(WORKER, async (r) => {
    await held;
    await r.continue().catch(() => {});
  });
  await studio.button("Generate a sampling design").click();
  await studio.choose("Fill in an example", "Ishigami");
  await studio.button("Generate the design").click();
  await expect(page.getByText("Generating the sampling design")).toBeVisible();
  await studio.open(file("lab.csv", toText(labTable())));
  release();
  await studio.done();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("lab.csv");
  await expect(studio.counts).toHaveText("300 rows, 4 inputs, 1 output");
});
