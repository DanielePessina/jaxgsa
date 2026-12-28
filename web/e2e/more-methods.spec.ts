/** The methods that start off: rank and HSIC. */

import { readXlsx } from "hucre/xlsx";
import { expect, file, labTable, test, toText } from "./helpers";

const PRESENT = ["PCE", "Shapley", "Borgonovo", "PAWN", "Optimal transport"];

/** The name, the key in the files, the indices, and the columns of the grid with the method on. */
const MORE = [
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

for (const { name, key, indices, intervals } of MORE) {
  test(`more methods: ${name} gives the same numbers with both engines, on its page and in the files`, async ({ studio, page }) => {
    await studio.open(file("lab.csv", toText(labTable())));
    await studio.openBox();

    for (const other of PRESENT) await studio.chip(other).click();
    await studio.chip(name).click();
    await studio.method(name);
    await expect(page.getByText(/JAX computed this in/)).toBeVisible();
    const line = page.getByText(/^The thin lines are 95% intervals/);

    if (intervals) await expect(line).toBeVisible();
    else await expect(line).toBeHidden();
    const jax = await studio.results();
    expect(new Set(jax.map((r) => r.method))).toEqual(new Set([key]));
    expect([...new Set(jax.map((r) => r.index))]).toEqual(indices);

    await page.getByRole("radio", { name: "Rust" }).click();
    await expect(page.getByText(/Rust computed this in/)).toBeVisible();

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

    if (intervals) expect(about).toContain("95% bootstrap intervals from 1000 resamples");
    studio.expectClean();
  });
}
