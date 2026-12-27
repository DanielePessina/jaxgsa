/** The page before there is a table, and the examples that fill it. */

import AxeBuilder from "@axe-core/playwright";
import { expect, file, labTable, Studio, test as base, toText } from "./helpers";

const test = base.extend<{ blank: Studio }>({
  blank: async ({ page }, use) => {
    await page.goto("/");
    await use(new Studio(page));
  },
});

test("start: three ways to begin, and nothing is computed", async ({ blank, page }) => {
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("No table yet");

  for (const name of ["Open your file", "Load an example", "Generate a sampling design"]) await expect(blank.button(name)).toHaveCount(1);
  await expect(page.getByRole("region", { name: "Results" })).toHaveCount(0);
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);

  await blank.button("Generate a sampling design").click();
  await expect(page.getByRole("dialog", { name: "Generate a sampling design" })).toBeVisible();
  blank.expectClean();
});

test("start: a file that cannot be read says so, and a good one opens", async ({ blank, page }) => {
  await page.getByLabel("Table file").setInputFiles(file("notes.pdf", "%PDF-1.7"));
  await expect(blank.alerts).toBeVisible();
  await blank.open(file("lab.csv", toText(labTable())));
  await blank.done();
  await expect(blank.alerts).toHaveCount(0);
});

test("start: a pasted table opens", async ({ blank, page }) => {
  await expect(blank.button("Open your file")).toBeVisible();
  await page.evaluate((text) => {
    const data = new DataTransfer();
    data.setData("text/plain", text);
    document.body.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, toText(labTable(), "\t"));
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Pasted table");
});

for (const name of ["Ishigami", "Linear", "Gaussian linear", "Sobol' G"]) {
  test(`start: the ${name} example comes with its outputs and exact indices`, async ({ blank, page }) => {
    await blank.example(name);
    await blank.done();
    expect((await blank.methods())[0]).toBe("Sobol");
    await blank.method("Sobol");
    await expect(page.getByText(`Exact values for ${name}`)).toBeVisible();
    blank.expectClean();
  });
}

for (const [name, outputs, first] of [["Environmental model", 6, "s0.5_t40 against"], ["Campbell2D", 5, "y(0, 0) against"]] as const) {
  test(`start: the ${name} example comes with ${outputs} outputs and its description`, async ({ blank, page }) => {
    await blank.example(name);
    await blank.done();
    expect((await blank.methods())[0]).toBe("Sobol");
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(name);
    await expect(page.getByRole("figure", { name: first })).toBeVisible();
    await page.setViewportSize({ width: 1440, height: 900 });

    const outside = await blank.grid.evaluate((grid) =>
      [...grid.querySelectorAll("th, td")].flatMap((cell) =>
        [...cell.querySelectorAll("button, [role=meter] > span:not([role=presentation])")].flatMap((e) => (e.getBoundingClientRect().right > cell.getBoundingClientRect().right - 3 || e.scrollWidth > e.clientWidth + 1 ? [e.textContent] : []))));

    expect(outside, "nothing in the grid runs into the next column").toEqual([]);
    await blank.button("About this example").click();
    const pane = page.getByRole("dialog", { name });
    await expect(pane.locator("math")).toBeVisible();
    await expect(pane.getByRole("table").last().getByRole("row")).toHaveCount(outputs + 1);
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
    blank.expectClean();
  });
}
