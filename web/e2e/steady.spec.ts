/** Nobody loses the place they read: the rows and the plot do not move while results and intervals arrive. */

import type { Page } from "@playwright/test";
import { expect, file, labTable, test, toText, type Studio } from "./helpers";

interface Seen {
  /** Every different set of positions, in whole pixels. */
  places: string[];
  /** Every different order of the rows. */
  orders: string[];
}

declare global {
  interface Window {
    seen: Seen;
    watching: number;
  }
}

/** Look at every frame from now on: where the rows and the plot are, and the order of the rows. */
async function watch(page: Page, title: string): Promise<void> {
  await page.evaluate((wanted) => {
    window.seen = { places: [], orders: [] };
    cancelAnimationFrame(window.watching);

    const note = (list: string[], what: string) => {
      if (list.at(-1) !== what) list.push(what);
    };

    const look = () => {
      window.watching = requestAnimationFrame(look);
      const grid = document.querySelector('[aria-label="All inputs and methods"]');
      const plot = document.querySelector("figure[aria-label]");

      if (!grid || !plot || document.querySelector("h1")?.textContent !== wanted) return;

      const boxes = [...grid.querySelectorAll("tbody tr"), plot].map((e) => {
        const { top, height } = e.getBoundingClientRect();

        return `${Math.round(top)}+${Math.round(height)}`;
      });

      note(window.seen.places, boxes.join(" "));
      note(window.seen.orders, [...grid.querySelectorAll("tbody th")].map((e) => e.textContent).join(", "));
    };

    look();
  }, title);
}

const seen = (page: Page) => page.evaluate(() => window.seen);

/** The cells that show an interval. */
const withIntervals = (studio: Studio) => studio.grid.locator('[role="meter"][aria-valuetext*="95% interval"]');

async function everythingIsThere(studio: Studio): Promise<void> {
  await studio.done();
  await expect(withIntervals(studio)).toHaveCount(16, { timeout: 40_000 });
}

for (const width of [1440, 1024]) {
  test(`steady: ${width} px wide, nothing moves while results and intervals arrive`, async ({ studio, page }) => {
    await page.setViewportSize({ width, height: 900 });
    await everythingIsThere(studio);
    await watch(page, "lab.csv");
    await studio.open(file("lab.csv", toText(labTable())));
    await everythingIsThere(studio);
    const first = await seen(page);
    expect(first.places, "places of the rows and the plot").toHaveLength(1);
    expect(first.orders.length, "from the order of the table to the order of the results, once").toBeLessThanOrEqual(2);

    // The other engine computes everything again.
    await watch(page, "lab.csv");
    await page.getByRole("radio", { name: "Blood" }).click();
    await expect(withIntervals(studio)).toHaveCount(0);
    await everythingIsThere(studio);
    const second = await seen(page);
    expect(second.places).toEqual(first.places);
    expect(second.orders).toEqual([first.orders.at(-1)]);
  });
}

test("steady: an order that the user chose stays for another output, and without one the rows sort once", async ({ studio, page }) => {
  // The second output reverses the ranks.
  const table = labTable().map((r, i) => [...r, i === 0 ? "Purity result" : Number(r[5]) ** 2]);
  await studio.open(file("two.csv", toText(table)));
  await everythingIsThere(studio);
  await expect(studio.grid.getByRole("row").nth(1)).toContainText("Temperature");

  await watch(page, "two.csv");
  await studio.choose("Output", "Purity result");
  await expect(studio.grid.getByRole("row").nth(1)).toContainText("pH");
  await everythingIsThere(studio);
  expect((await seen(page)).orders.length).toBeLessThanOrEqual(2);

  await studio.button(/^Sort by PAWN/).click();
  await expect(studio.grid.locator('th[aria-sort="descending"]')).toContainText("PAWN");
  await watch(page, "two.csv");
  await studio.choose("Output", "Yield (%)");
  await everythingIsThere(studio);
  expect((await seen(page)).orders).toHaveLength(1);
  // No column explains this order now, so none is marked.
  await expect(studio.grid.locator('th[aria-sort="descending"]')).toHaveCount(0);
});
