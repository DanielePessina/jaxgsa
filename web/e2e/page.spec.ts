/** The page itself: examples, memory, keyboard, screen reader, themes, small windows. */

import AxeBuilder from "@axe-core/playwright";
import { expect, expectClose, file, ISHIGAMI, labTable, test, toText, values } from "./helpers";

test("the example table runs from start to finish", async ({ studio, page }) => {
  await studio.button("Open an example table").click();
  await page.getByRole("checkbox", { name: /Leave these 3 rows out/ }).check();
  await studio.run();
  await expect(page.getByRole("heading", { name: "What moves Yield (%)" })).toBeVisible();
  const chart = await studio.download("Chart (.png)");
  expect(chart.bytes.subarray(1, 4).toString()).toBe("PNG");
  studio.expectClean();
});

test("a benchmark example shows the exact values next to the result", async ({ studio, page }) => {
  await studio.button("Describe my inputs").click();
  await page.getByLabel("Start from an example").selectOption("ishigami");
  await page.getByRole("radio", { name: /^Sobol/ }).check();
  await page.getByLabel("Base samples (a power of 2)").fill("2048");
  await studio.button("Make the run table").click();
  await studio.button("Fill in the results").click();
  await studio.run();
  await expect(page.getByText(/Exact values for Ishigami: S1 0\.314, 0\.442, 0\.000/)).toBeVisible();
  expectClose(values(await studio.results(), "sobol", "S1"), ISHIGAMI.S1, 0.05, "Sobol S1");
  studio.expectClean();
});

test("a reload keeps the study form, and the user can clear it", async ({ studio, page }) => {
  await studio.button("Describe my inputs").click();
  await page.getByLabel("Name of input 1").fill("Flow");
  await page.reload();
  await studio.button("Describe my inputs").click();
  await expect(page.getByLabel("Name of input 1")).toHaveValue("Flow");
  await studio.button("Forget my saved study").click();
  await studio.button("Describe my inputs").click();
  await expect(page.getByLabel("Name of input 1")).toHaveValue("");
});

test("damaged saved settings do not break the page", async ({ studio, page }) => {
  await page.evaluate(() => {
    for (const key of ["study-inputs", "study-outputs", "study-method", "study-size", "study-recipe", "pce-order", "methods"]) {
      localStorage.setItem(`jaxgsa-studio:${key}`, JSON.stringify({ v: 1, value: { bad: [1, null] } }));
    }
  });
  await page.reload();
  await studio.drop(file("lab.csv", toText(labTable(60))));
  await expect(studio.summary("Outputs")).toHaveText("Yield (%)");
  await studio.button("Start over").click();
  await studio.button("Describe my inputs").click();
  await expect(page.getByLabel("Name of input 1")).toBeVisible();
  expect(studio.problems).toEqual([]);
});

test("the whole of 'I already have data' works with the keyboard", async ({ studio, page }) => {
  const press = async (name: RegExp, key: string) => {
    for (let i = 0; i < 80; i++) {
      const text = await page.evaluate(() => {
        const el = document.activeElement;

        return el?.getAttribute("aria-label") ?? el?.closest("label")?.textContent ?? el?.textContent ?? "";
      });

      if (name.test(text)) return page.keyboard.press(key);
      await page.keyboard.press("Tab");
    }

    throw new Error(`Tab never reached ${name}`);
  };

  await press(/^Open an example table$/, "Enter");
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
  await press(/^Leave these 3 rows out/, "Space");
  await press(/^Use these ranges and compute/, "Enter");
  await expect(page.locator("#results-heading")).toBeFocused();
  await expect(studio.button("CSV")).toBeVisible();
  await expect(page.getByRole("status")).toHaveText("Results are ready for 4 methods.");
  const download = page.waitForEvent("download");
  await press(/^ ?Excel$/, "Enter");
  expect((await download).suggestedFilename()).toBe("results.xlsx");
});

for (const scheme of ["light", "dark"] as const) {
  test(`every screen passes the accessibility checks in ${scheme} mode`, async ({ studio, page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.reload();

    const check = async (screen: string) => {
      // A button that fades in has a lower contrast for a moment.
      await page.evaluate(() => Promise.all(document.getAnimations().map((a) => a.finished)));
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect(violations.map((v) => `${v.id}: ${v.nodes[0].html.slice(0, 160)} ${v.nodes[0].failureSummary}`), screen).toEqual([]);
    };

    await check("start");
    await studio.button("Open an example table").click();
    await expect(page.getByText("cannot be used as they are")).toBeVisible();
    await check("problems");
    await page.getByRole("checkbox", { name: /Leave these 3 rows out/ }).check();
    await studio.run();
    await page.getByText("All values", { exact: true }).click();
    await check("results");
    await studio.button("Start over").click();
    await studio.button("Describe my inputs").click();
    await page.getByLabel("Start from an example").selectOption("reactor");
    await page.getByRole("radio", { name: /^Morris/ }).check();
    await check("form");
    await studio.button("Make the run table").click();
    await expect(page.getByText("you fill this in").first()).toBeVisible();
    await check("run table");
  });
}

for (const width of [1280, 760, 420]) {
  test(`nothing is cut off in a window ${width} px wide`, async ({ studio, page }) => {
    await page.setViewportSize({ width, height: 800 });

    const check = async (screen: string) => {
      const wide = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(wide, `${screen} scrolls sideways`).toBeLessThanOrEqual(0);
    };

    await check("start");
    await studio.button("Open an example table").click();
    await page.getByRole("checkbox", { name: /Leave these 3 rows out/ }).check();
    await check("table");
    await studio.run();
    await check("results");
    await studio.button("Start over").click();
    await studio.button("Describe my inputs").click();
    await page.getByLabel("Start from an example").selectOption("reactor");
    await page.getByRole("radio", { name: /^Sobol/ }).check();
    await check("form");
    await studio.button("Make the run table").click();
    await expect(page.getByText("you fill this in").first()).toBeVisible();
    await check("run table");
  });
}
