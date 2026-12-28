/** The methods that start off: HDMR, VKOGA, rank and HSIC. */

import { readXlsx } from "hucre/xlsx";
import { expect, file, labTable, test, toText } from "./helpers";

const PRESENT = ["PCE", "Shapley", "Borgonovo", "PAWN", "Optimal transport"];

/** The name, the key in the files, the indices, and the columns of the grid with the method on. */
const MORE = [
  { name: "HDMR", key: "hdmr", indices: ["S1", "ST"], grid: ["PCE", "Shapley", "HDMR", "Borgonovo", "PAWN", "Optimal transport"], intervals: true },
  { name: "VKOGA", key: "vkoga", indices: ["S1", "ST"], grid: ["PCE", "Shapley", "VKOGA", "Borgonovo", "PAWN", "Optimal transport"], intervals: true, onClick: true },
  { name: "Rank", key: "rank", indices: ["S1"], grid: ["PCE", "Shapley", "Rank", "Borgonovo", "PAWN", "Optimal transport"], intervals: true },
  { name: "HSIC", key: "hsic", indices: ["R2", "T", "p-value"], grid: [...PRESENT, "HSIC"], intervals: false },
];

test("more methods: they start off, and a click brings each of them until the next visit", async ({ studio }) => {
  await studio.done();
  expect(await studio.methods()).toEqual(PRESENT);
  await expect(studio.box).toContainText(`5 on, ${MORE.length} off, 4 cannot use these rows`);
  await studio.openBox();

  for (const { name, grid } of MORE) {
    await expect(studio.chip(name)).toHaveAttribute("aria-pressed", "false");
    await studio.chip(name).click();
    await studio.done();
    expect(await studio.methods()).toEqual(grid);
    await studio.restart();
    await studio.done();
    expect(await studio.methods(), "after a reload").toEqual(grid);
    await expect(studio.chip(name)).toHaveAttribute("aria-pressed", "true");
    await studio.chip(name).click();
  }

  studio.expectClean();
});

for (const { name, key, indices, intervals, onClick } of MORE) {
  test(`more methods: ${name} gives the same numbers with both engines, on its page and in the files`, async ({ studio, page }) => {
    // The search and the fits of VKOGA grow fast with the rows, and a slow computer runs them too.
    await studio.open(file("lab.csv", toText(labTable(onClick ? 120 : 300))));
    await studio.openBox();

    for (const other of PRESENT) await studio.chip(other).click();
    await studio.chip(name).click();
    await studio.method(name);
    await expect(page.getByText(/JAX computed this in/)).toBeVisible();
    const line = page.getByText(/^The thin lines are 95% intervals/);

    if (onClick) await expect(page.getByText(/^The 95% intervals take about/)).toBeVisible();
    else if (intervals) await expect(line).toBeVisible();
    else await expect(line).toBeHidden();
    const jax = await studio.results();
    expect(new Set(jax.map((r) => r.method))).toEqual(new Set([key]));
    expect([...new Set(jax.map((r) => r.index))]).toEqual(indices);

    await page.getByRole("radio", { name: "Rust" }).click();
    await expect(page.getByText(/Rust computed this in/)).toBeVisible();

    if (onClick) {
      // Every resample is a new fit, so take the fewest that the page allows.
      await page.getByRole("button", { name: "Settings", exact: true }).click();
      await page.getByLabel("Resamples for the intervals").fill("100");
      await studio.closePopover();
      await page.getByRole("button", { name: "Compute the intervals" }).click();
    }

    if (intervals) await expect(line).toBeVisible();
    const rust = await studio.results();
    // The engines draw other random orders for a p-value.
    jax.filter((r) => r.index !== "p-value").forEach((r) => expect(Math.abs((rust.find((o) => o.input === r.input && o.index === r.index)?.value ?? NaN) - r.value), `${r.input} ${r.index}`).toBeLessThanOrEqual(1e-8 + 1e-6 * Math.abs(r.value)));

    const { sheets } = await readXlsx(new Uint8Array((await studio.export("Excel")).bytes));
    const own = sheets.find((s) => s.name === key);
    expect(own?.rows[0].slice(4)).toEqual(indices.flatMap((i) => [i, `${i} low`, `${i} high`]));
    expect(own?.rows).toHaveLength(5);
    const about = sheets.find((s) => s.name === "About")?.rows.map((r) => r.join(" ")).join("\n") ?? "";
    expect(about).toContain("engine rust");

    if (key === "vkoga") expect(about).toMatch(/^fit .*: CV RMSE [\d.e-]+, gamma \(width\) [\d.e-]+, ridge \(smoothing\) [\d.e-]+/m);

    if (intervals) expect(about).toContain(`95% bootstrap intervals from ${onClick ? 100 : 1000} resamples`);
    studio.expectClean();
  });
}

test("more methods: HDMR needs more rows with Rust, and comes back with JAX", async ({ studio, page }) => {
  await studio.open(file("few.csv", toText(labTable(120))));
  await studio.openBox();
  await studio.chip("HDMR").click();
  await expect(studio.box).toContainText(`${PRESENT.length + 1} on`);
  await page.getByRole("radio", { name: "Rust" }).click();
  await expect(studio.box).toContainText("the Rust engine needs at least 150 rows for 4 inputs. There are 120");
  await page.getByRole("radio", { name: "JAX" }).click();
  await studio.method("HDMR");
  await expect(page.getByText(/^The fitted curves and surfaces explain \d/)).toBeVisible();
  await expect(page.getByText("Below 300 rows, the numbers of HDMR may be unstable. There are 120.")).toBeVisible();
  studio.expectClean();
});

test("more methods: the number of a negative index stands clear of its bar and its interval", async ({ studio, page }) => {
  await studio.openBox();
  await studio.chip("Rank").click();
  await studio.method("Rank");
  await expect(page.getByText(/^The thin lines are 95% intervals/)).toBeVisible();
  // pH is last, and the only value below 0.
  const number = page.locator(".recharts-label-list text").last();
  await expect(number).toHaveText(/^[-−]0\.\d/);

  // The chart can still be drawn anew, and then a part has no place for a moment.
  await expect(async () => {
    const left = (await number.boundingBox())?.x ?? 0;

    for (const part of [".recharts-bar-rectangle path", ".recharts-errorBar"]) {
      const box = await page.locator(part).filter({ visible: true }).nth(3).boundingBox({ timeout: 1000 });
      expect(left, part).toBeGreaterThanOrEqual((box?.x ?? Infinity) + (box?.width ?? 0));
    }
  }).toPass({ timeout: 15_000 });
});
