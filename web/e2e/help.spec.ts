/** The help over the page, and the walkthrough. */

import AxeBuilder from "@axe-core/playwright";
import { expect, file, labTable, Studio, test, toText } from "./helpers";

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
  await expect(stop).toContainText("1 of 7");
  await expect(stop).toContainText("Your table");

  for (let n = 2; n <= 7; n++) {
    await page.keyboard.press("ArrowRight");
    await expect(stop).toContainText(`${n} of 7`);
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
  await expect(page.locator(".studio-tour")).toContainText("1 of 7");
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
  await expect(page.locator(".studio-tour")).toContainText("1 of 7");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Reactor");
});
