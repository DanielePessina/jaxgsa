/** The page itself: the example, memory, keyboard, screen reader, themes, window sizes. */

import AxeBuilder from "@axe-core/playwright";
import { expect, expectClose, file, ISHIGAMI, labTable, test, toText, values } from "./helpers";

test("an example opens with its results", async ({ studio, page }) => {
  await studio.done();
  await expect(studio.counts).toHaveText("400 rows, 4 inputs, 2 outputs");
  expect(await studio.methods()).toEqual(["PCE", "Shapley", "Borgonovo", "PAWN", "Optimal transport"]);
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

test("the inputs fit in a laptop window, and another output comes into view", async ({ studio, page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await studio.done();
  const table = await page.getByRole("region", { name: "Table", exact: true }).boundingBox();

  const input = await studio.button("Settings of pH").boundingBox();
  const right = (table?.x ?? 0) + (table?.width ?? 0) + 1;
  expect((input?.x ?? Infinity) + (input?.width ?? 0)).toBeLessThanOrEqual(right);

  // Another output brings its column into view.
  await studio.choose("Output", "Purity (%)");
  await expect(async () => {
    const shown = await studio.header("Purity (%)").boundingBox();
    expect((shown?.x ?? Infinity) + (shown?.width ?? 0)).toBeLessThanOrEqual(right);
  }).toPass();
});

test("the boxes of a sampling design have headings that follow the distribution", async ({ studio, page }) => {
  await studio.button("Generate a sampling design").click();
  await studio.button("Add an input").click();
  const list = page.getByRole("dialog").getByRole("list").first();
  await expect(list.getByText("Lowest value", { exact: true })).toHaveCount(1);
  await studio.choose("Distribution of input 2", "Normal");
  await expect(list.getByRole("listitem").nth(1).getByText("Mean", { exact: true })).toBeVisible();
  await expect(list.getByRole("listitem").nth(0).getByText("Mean", { exact: true })).toHaveCount(0);
});

test("a benchmark example shows the exact values next to the result", async ({ studio, page }) => {
  await studio.button("Generate a sampling design").click();
  await studio.choose("Fill in an example", "Ishigami");
  await page.getByRole("radio", { name: /^Sobol/ }).check();
  await page.getByLabel("Base samples").fill("2048");
  await studio.button("Generate the design").click();
  await studio.button("Fill in the Ishigami example").click();
  await studio.method("Sobol");
  await expect(page.getByText(/Exact values for Ishigami: S1 0\.314, 0\.442, 0\.000/)).toBeVisible();
  expectClose(values(await studio.results(), "sobol", "S1"), ISHIGAMI.S1, 0.05, "Sobol S1");
  studio.expectClean();
});

test("the study form starts on a random sample, a reload keeps it, and the user can clear it", async ({ studio, page }) => {
  const [random, sobol] = [/^Random sample/, /^Sobol/].map((name) => page.getByRole("radio", { name }));
  await studio.button("Generate a sampling design").click();
  await expect(random).toBeChecked();
  await page.getByLabel("Name of input 1").fill("Flow");
  await sobol.check();
  await studio.restart();
  await studio.button("Generate a sampling design").click();
  await expect(page.getByLabel("Name of input 1")).toHaveValue("Flow");
  await expect(sobol).toBeChecked();
  await studio.button("Clear the form").click();
  await expect(page.getByLabel("Name of input 1")).toHaveValue("");
  await expect(random).toBeChecked();
});

test("damaged saved settings do not break the page", async ({ studio, page }) => {
  await page.evaluate(() => {
    for (const key of ["form", "study", "order"]) localStorage.setItem(`jaxgsa-studio:v2:${key}`, '{"inputs":[1,null],"method":"x"');
  });
  await studio.restart();
  await studio.open(file("lab.csv", toText(labTable(60))));
  await studio.done();
  await studio.button("Generate a sampling design").click();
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
    await studio.restart();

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
    await studio.button("Generate a sampling design").click();
    await studio.button("Generate the design").click();
    await expect(page.getByText("Give this a name.").first()).toBeVisible();
    await check("form with errors");
    await studio.choose("Fill in an example", "Reactor");
    await studio.button("Generate the design").click();
    await expect(page.getByText("you fill this in").first()).toBeVisible();
    await check("sampling design");
  });
}

test("the header fits at 1024 px and keeps the table name at 1280 px", async ({ studio, page }) => {
  await studio.done();
  const h1 = page.locator("header h1");

  const overlaps = async () =>
    page.evaluate(() => {
      const header = document.querySelector("header");
      const name = header.querySelector("h1").parentElement;
      const firstAction = [...header.querySelectorAll("button")].find((b) => b.textContent?.includes("Load an example"));
      const a = name.getBoundingClientRect();
      const b = firstAction.getBoundingClientRect();

      return a.right > b.left && b.right > a.left && a.bottom > b.top && b.bottom > a.top;
    });

  for (const width of [1024, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    expect(await overlaps(), `header overlap at ${width}`).toBe(false);
    const box = await h1.boundingBox();
    expect(box?.width ?? 0, `table name at ${width}`).toBeGreaterThanOrEqual(50);
    await expect(h1).toHaveText("Reactor");
  }

  await page.setViewportSize({ width: 1024, height: 800 });
  const generate = page.getByRole("button", { name: "Generate a sampling design", exact: true });
  const open = page.getByRole("button", { name: "Open your file", exact: true });
  await expect(generate).toBeVisible();
  await expect(open).toBeVisible();
  expect((await generate.boundingBox())?.width ?? Infinity).toBeLessThanOrEqual(44);
  expect((await open.boundingBox())?.width ?? Infinity).toBeLessThanOrEqual(44);

  await page.setViewportSize({ width: 1280, height: 800 });
  expect((await generate.boundingBox())?.width ?? 0).toBeGreaterThan(150);
  expect((await open.boundingBox())?.width ?? 0).toBeGreaterThan(100);
});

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

test("a narrow range far from zero keeps its digits", async ({ studio }) => {
  const rows = Array.from({ length: 60 }, (_, i) => [101300 + ((i * 37) % 60) * 0.8, (i * 7) % 60, 0].map(String));
  const table = [["Pressure (Pa)", "Flow", "Yield"], ...rows.map(([p, f]) => [p, f, String(Number(p) - 101300 + Number(f))])];
  await studio.open(file("narrow.csv", toText(table)));
  await expect(studio.header("Pressure (Pa)")).toContainText("101300 to 101347");
});

test("the groups of columns fold, and a folded group still shows its problems", async ({ studio, page }) => {
  const broken = labTable();
  broken[2][2] = "n/a";
  await studio.open(file("lab.csv", toText(broken)));
  await studio.button("Inputs").click();
  await expect(studio.button("Inputs (4)")).toBeFocused();
  await expect(studio.button("Inputs (4)")).toHaveAttribute("aria-expanded", "false");
  await expect(studio.button("Settings of pH")).toHaveCount(0);
  await expect(page.getByRole("img", { name: "1 value here cannot be used: Temperature (°C)" })).toBeVisible();

  // The way to the row opens the group again.
  await studio.button("Show them").click();
  await studio.button(/n\/a/).click();
  await studio.closePopover();
  await expect(studio.button("Settings of pH")).toBeVisible();

  await studio.button("Outputs").click();
  await expect(studio.button("Outputs (1)")).toBeVisible();
  await page.keyboard.press("Enter");
  await expect(studio.button("Settings of Yield (%)")).toBeVisible();
});

test("optimal transport: the two parts of the bar, the noise floor and the view of the plot", async ({ studio, page }) => {
  await studio.done();
  const bar = studio.grid.getByRole("meter", { name: "Temperature (°C), Optimal transport ot" });
  await expect(bar).toHaveAttribute("aria-valuetext", /shift of the mean 0\.\d+, change of the spread or the shape 0\.\d+, noise floor 0\.\d+/);
  await expect(page.getByText("noise floor: an input without any effect")).toBeVisible();
  const plot = page.getByRole("figure", { name: "Yield (%) against Temperature (°C)" });
  await expect(plot).toContainText("Line: median output in 8 slices");
  await page.getByRole("radio", { name: "Median" }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(plot).toContainText("middle 80% of all rows");
  await expect(plot).toContainText("in 10 slices with equal numbers of rows");
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);

  await studio.method("Optimal transport");
  await expect(page.getByRole("columnheader", { name: "noise floor" })).toBeVisible();
  await expect(page.getByText("noise floor: an input without any effect")).toBeVisible();
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  studio.expectClean();
});
