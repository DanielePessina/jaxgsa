/** The page itself: the example, memory, keyboard, screen reader, themes, window sizes. */

import AxeBuilder from "@axe-core/playwright";
import { expect, expectClose, file, ISHIGAMI, labTable, test, toText, values } from "./helpers";

test("the page opens with an example and its results", async ({ studio, page }) => {
  await studio.done();
  await expect(studio.counts).toHaveText("400 rows, 4 inputs, 2 outputs");
  expect(await studio.methods()).toEqual(["PCE", "Shapley", "Borgonovo", "PAWN"]);
  await expect(page.getByRole("figure", { name: "Yield (%) against Temperature (°C)" })).toBeVisible();
  await studio.method("PCE");
  await expect(page.locator(".recharts-bar-rectangle").first()).toBeVisible();
  const chart = await studio.export("image");
  expect(chart.name).toBe("pce-Yield-.png");
  expect(chart.bytes.subarray(1, 4).toString()).toBe("PNG");
  await expect(page.getByText(/The fitted polynomial explains/)).toBeVisible();
  await expect(page.getByText(/^S1 is the share/)).toBeHidden();
  await page.getByText("About these numbers").click();
  await expect(page.getByText(/^S1 is the share/)).toBeVisible();
  studio.expectClean();
});

test("the inputs of the example and the chosen output fit in a laptop window", async ({ studio, page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await studio.done();
  const table = await page.getByRole("region", { name: "Table", exact: true }).boundingBox();

  for (const output of ["Yield (%)", "Purity (%)"]) {
    await studio.choose("Output", output);
    await expect(studio.header(output).getByRole("button", { name: `Plot ${output}` })).toHaveAttribute("aria-pressed", "true");
    const shown = await studio.header(output).boundingBox();
    expect((shown?.x ?? Infinity) + (shown?.width ?? 0), output).toBeLessThanOrEqual((table?.x ?? 0) + (table?.width ?? 0) + 1);
    const input = await studio.button("Settings of pH").boundingBox();
    expect((input?.x ?? Infinity) + (input?.width ?? 0), "the last input is not under the output").toBeLessThanOrEqual((shown?.x ?? 0) + 1);
  }
});

test("the boxes of a run table have headings that follow the distribution", async ({ studio, page }) => {
  await studio.button("Make a run table").click();
  await studio.button("Add an input").click();
  const list = page.getByRole("dialog").getByRole("list").first();
  await expect(list.getByText("Lowest value", { exact: true })).toHaveCount(1);
  await studio.choose("Distribution of input 2", "Normal");
  await expect(list.getByRole("listitem").nth(1).getByText("Mean", { exact: true })).toBeVisible();
  await expect(list.getByRole("listitem").nth(0).getByText("Mean", { exact: true })).toHaveCount(0);
});

test("a benchmark example shows the exact values next to the result", async ({ studio, page }) => {
  await studio.button("Make a run table").click();
  await studio.choose("Fill in an example", "Ishigami");
  await page.getByLabel("Base samples").fill("2048");
  await studio.button("Make the run table").click();
  await studio.button("Fill in the Ishigami example").click();
  await studio.method("Sobol");
  await expect(page.getByText(/Exact values for Ishigami: S1 0\.314, 0\.442, 0\.000/)).toBeVisible();
  expectClose(values(await studio.results(), "sobol", "S1"), ISHIGAMI.S1, 0.05, "Sobol S1");
  studio.expectClean();
});

test("a reload keeps the study form, and the user can clear it", async ({ studio, page }) => {
  await studio.button("Make a run table").click();
  await page.getByLabel("Name of input 1").fill("Flow");
  await page.reload();
  await studio.button("Make a run table").click();
  await expect(page.getByLabel("Name of input 1")).toHaveValue("Flow");
  await studio.button("Clear the form").click();
  await expect(page.getByLabel("Name of input 1")).toHaveValue("");
});

test("damaged saved settings do not break the page", async ({ studio, page }) => {
  await page.evaluate(() => {
    for (const key of ["form", "study", "order"]) localStorage.setItem(`jaxgsa-studio:v2:${key}`, '{"inputs":[1,null],"method":"x"');
  });
  await page.reload();
  await studio.open(file("lab.csv", toText(labTable(60))));
  await studio.done();
  await studio.button("Make a run table").click();
  await expect(page.getByLabel("Name of input 1")).toHaveValue("");
  expect(studio.problems).toEqual([]);
});

test("the table, the settings of a column and the results work with the keyboard", async ({ studio, page }) => {
  await studio.done();
  await studio.button("Settings of Temperature (°C)").focus();
  await page.keyboard.press("Enter");
  await expect(page.getByLabel("Lowest value")).toBeVisible();
  await studio.closePopover();
  await studio.grid.getByRole("button", { name: "Plot pH" }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("figure", { name: "Yield (%) against pH" })).toBeVisible();
  await studio.button("Details of PCE").focus();
  await page.keyboard.press("Enter");
  await page.getByRole("tab", { name: "PCE" }).focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("tab", { name: "Shapley" })).toHaveAttribute("aria-selected", "true");
  await studio.button("Export").focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("menuitem").first()).toBeFocused();
  const { name } = await studio.download(() => page.keyboard.press("Enter"));
  expect(name).toBe("results.xlsx");
});

for (const scheme of ["light", "dark"] as const) {
  test(`every screen passes the accessibility checks in ${scheme} mode`, async ({ studio, page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.reload();

    const check = async (screen: string) => {
      // Something that fades in has a lower contrast for a moment. A turning symbol never ends.
      await page.evaluate(() => Promise.all(document.getAnimations().flatMap((a) => (a.effect?.getComputedTiming().endTime === Infinity ? [] : [a.finished]))));
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect.soft(violations.map((v) => `${v.id}: ${v.nodes[0].html.slice(0, 200)} ${v.nodes[0].failureSummary}`), screen).toEqual([]);
    };

    await studio.done();
    await check("example");
    await studio.method("PCE");
    await check("one method");
    await studio.column("pH");
    await check("column settings");
    await studio.closePopover();
    const broken = labTable();
    broken[5][2] = "";
    await studio.open(file("lab.csv", toText(broken)));
    await expect(studio.alerts).toBeVisible();
    await check("problems");
    await studio.button("Make a run table").click();
    await studio.button("Make the run table").click();
    await expect(page.getByText("Give this a name.").first()).toBeVisible();
    await check("form with errors");
    await studio.choose("Fill in an example", "Reactor");
    await studio.button("Make the run table").click();
    await expect(page.getByText("you fill this in").first()).toBeVisible();
    await check("run table");
  });
}

for (const width of [1920, 1280, 1024]) {
  test(`the page does not scroll in a window ${width} px wide`, async ({ studio, page }) => {
    await page.setViewportSize({ width, height: 800 });
    await studio.done();

    for (const view of ["all methods", "one method"]) {
      if (view === "one method") await studio.method("PCE");
      const over = await page.evaluate(() => [document.documentElement.scrollWidth - innerWidth, document.documentElement.scrollHeight - innerHeight]);
      expect(Math.max(...over), view).toBeLessThanOrEqual(0);
    }
  });
}
