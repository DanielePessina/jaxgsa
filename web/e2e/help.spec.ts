/** The help over the page, and the walkthrough. */

import AxeBuilder from "@axe-core/playwright";
import { expect, expectClose, file, ISHIGAMI, labTable, Studio, test, toText } from "./helpers";

test("help: the header opens it, and a question mark opens the method", async ({ studio, page }) => {
  const pane = page.getByRole("dialog", { name: "Help" });
  await studio.button(/^Help$/).click();
  await expect(pane.getByRole("heading", { level: 3 })).toHaveText("About the methods");
  await pane.getByRole("button", { name: "Shapley" }).click();
  await pane.getByText("More", { exact: true }).click();
  await expect(pane.getByText(/not SHAP values/)).toBeVisible();
  await expect(pane.getByRole("link", { name: "Owen (2014)" })).toHaveAttribute("href", "https://doi.org/10.1137/130936233");

  for (const topic of await pane.getByRole("navigation").getByRole("button").all()) {
    await topic.click();
    expect((await new AxeBuilder({ page }).include("[role=dialog]").analyze()).violations).toEqual([]);
  }

  await page.keyboard.press("Escape");
  await expect(pane).toHaveCount(0);
  await expect(studio.button(/^Help$/)).toBeFocused();

  await studio.button("Help for PAWN").click();
  await expect(pane.getByRole("heading", { level: 3 })).toHaveText("PAWN");
  studio.expectClean();
});

test("tour: it walks over the page with the keyboard, and Esc ends it", async ({ studio, page }) => {
  await studio.button("Show me around").click();
  const stop = page.locator(".studio-tour");
  await expect(stop).toContainText("1 of 8");
  await expect(stop).toContainText("Your table");

  for (let n = 2; n <= 8; n++) {
    await page.keyboard.press("ArrowRight");
    await expect(stop).toContainText(`${n} of 8`);
    const [box, size] = [await stop.boundingBox(), page.viewportSize()];
    expect(box && size && box.x >= 0 && box.y >= 0 && box.x + box.width <= size.width && box.y + box.height <= size.height, `step ${n} is on the screen`).toBe(true);
  }

  await page.keyboard.press("Escape");
  await expect(stop).toHaveCount(0);
  await expect(studio.button("Show me around")).toBeFocused();
  studio.expectClean();
});

test("tour: it loads an example only when there is no table", async ({ studio, page }) => {
  await studio.open(file("mine.csv", toText(labTable())));
  await studio.button(/^Help$/).click();
  await page.getByRole("dialog", { name: "Help" }).getByRole("button", { name: "Show me around" }).click();
  await expect(page.locator(".studio-tour")).toContainText("1 of 8");
  await page.keyboard.press("Escape");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("mine.csv");

  // A table without results has fewer stops.
  await studio.open(file("no-numbers.csv", "a,b\nx,y\nz,w\n"));
  await studio.button("Show me around").click();
  await expect(page.locator(".studio-tour")).toContainText("Your table");
  await page.keyboard.press("Escape");
  await expect(page.locator(".studio-tour")).toHaveCount(0);

  await page.reload();
  const blank = new Studio(page);
  await blank.button("Show me around").click();
  await expect(page.locator(".studio-tour")).toContainText("1 of 8");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Reactor");
});

test("example: the i opens its description over the table, and the results stay in use", async ({ studio, page }) => {
  const info = page.getByRole("button", { name: "About this example" });
  await info.click();
  const pane = page.getByRole("dialog", { name: "Reactor" });
  await expect(pane.locator("math")).toBeVisible();
  await expect(pane.getByRole("cell", { name: "Residence time" })).toBeVisible();

  await studio.example("Ishigami");
  const next = page.getByRole("dialog", { name: "Ishigami" });
  await expect(next.getByText("The computed values come from Sobol")).toBeVisible();
  const cells = await next.getByRole("row", { name: /^x1/ }).last().getByRole("cell").allTextContents();
  expectClose(cells.slice(1).map(Number), [ISHIGAMI.S1[0], ISHIGAMI.S1[0], ISHIGAMI.ST[0], ISHIGAMI.ST[0]], 0.08, "exact and computed");
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);

  // The panel leaves the results free.
  await studio.method("Sobol");
  await expect(next).toBeVisible();
  await page.getByRole("button", { name: "Show me around" }).click();
  await expect(page.locator(".studio-tour")).toContainText("1 of 8");
  await page.keyboard.press("Escape");
  await expect(next).toHaveCount(0);

  await info.click();
  await page.keyboard.press("Escape");
  await expect(next).toHaveCount(0);
  await expect(info).toBeFocused();

  // A file of the user is no example.
  await studio.open(file("mine.csv", toText(labTable())));
  await expect(info).toHaveCount(0);
  studio.expectClean();
});
