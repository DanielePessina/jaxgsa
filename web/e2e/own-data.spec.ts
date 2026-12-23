/** "I already have data": one table with inputs and results. */

import { readFile } from "node:fs/promises";
import { expect, expectClose, file, labTable, LAB_INPUTS, test, toText, values, type Grid, type UploadFile } from "./helpers";

const lab = labTable();

const comma = (rows: Grid): Grid => rows.map((r, i) => r.map((c) => (i > 0 && Number.isFinite(c) ? String(c).replace(".", ",") : c)));

const FILES: [string, () => UploadFile][] = [
  ["comma-separated with quoted notes", () => file("lab.csv", toText(lab))],
  ["semicolons and decimal commas", () => file("lab.csv", toText(comma(lab), ";"))],
  ["tabs", () => file("lab.tsv", toText(lab, "\t"))],
  ["title rows above the header", () => file("lab.csv", `Pilot plant, campaign 7\nExported 2026-03-02\n\n${toText(lab)}`)],
  ["Windows characters", () => file("lab.csv", Buffer.from(toText(lab), "latin1"))],
];

for (const [name, make] of FILES) {
  test(`own data: a table with ${name}`, async ({ studio }) => {
    await studio.drop(make());
    await expect(studio.summary("Inputs")).toHaveText(LAB_INPUTS);
    await expect(studio.summary("Outputs")).toHaveText("Yield (%)");
    await expect(studio.summary("Ignored")).toHaveText("Sample ID, Operator, Volume (L), Notes");
    await studio.chooseMethods(["PCE"]);
    await studio.run();

    // Every version of the file holds the same numbers.
    expectClose(values(await studio.results(), "pce", "ST"), REFERENCE_ST, 1e-9, "PCE ST");
    studio.expectClean();
  });
}

/** From the comma-separated version. The point is that all versions agree. */
const REFERENCE_ST = [0.5412651613160521, 0.15620798588410648, 0.3135641740113275, 0.0020278559029636503];

test("own data: an Excel workbook with several sheets and title rows", async ({ studio, page }) => {
  await studio.drop("e2e/fixtures/campaign.xlsx");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("campaign.xlsx");
  await expect(page.getByLabel("Sheet", { exact: true })).toHaveValue("1");
  await expect(studio.summary("Inputs")).toHaveText(LAB_INPUTS);
  await expect(studio.summary("Outputs")).toHaveText("Yield (%), Purity (%)");
  await studio.run();
  await expect(page.getByRole("img", { name: /PCE indices for Yield/ })).toBeVisible();

  await page.getByLabel("Output", { exact: true }).selectOption("Purity (%)");
  await expect(page.getByRole("heading", { name: "What moves Purity (%)" })).toBeVisible();

  for (const m of ["Shapley", "Borgonovo", "PAWN"]) {
    await studio.button(m).click();
    await expect(page.getByRole("img", { name: new RegExp(`${m} indices for Purity`) })).toBeVisible();
  }

  const { name, bytes } = await studio.download("Excel");
  expect(name).toBe("results.xlsx");
  expect(bytes.subarray(0, 2).toString()).toBe("PK");
  studio.expectClean();
});

test("own data: rows that cannot be used are left out only with consent", async ({ studio, page }) => {
  const broken = labTable();
  broken[5][2] = "";
  broken[9][7] = "n/a";
  broken[12][7] = "<LOD";
  await studio.drop(file("lab.csv", toText(broken)));

  await expect(page.getByText("3 rows of 300 cannot be used as they are.")).toBeVisible();
  await expect(studio.compute).toBeDisabled();

  // A problem leads to its row.
  await studio.button(/H10 .*n\/a/).click();
  await expect(page.locator('[data-row="9"]')).toBeFocused();

  await page.getByRole("checkbox", { name: "Leave these 3 rows out" }).check();
  await studio.chooseMethods(["PCE"]);
  await studio.run();
  await expect(page.getByText("From 297 rows. 3 rows left out.")).toBeVisible();

  // Taking the consent back removes the results that depended on it.
  await page.getByRole("checkbox", { name: "Leave these 3 rows out" }).uncheck();
  await expect(studio.button("CSV")).toHaveCount(0);
});

test("own data: ranges are a guess until the user confirms them, and they change the result", async ({ studio, page }) => {
  await studio.drop(file("lab.csv", toText(lab)));
  await expect(page.getByText("A guess from your table")).toHaveCount(4);
  await studio.chooseMethods(["PCE"]);
  await expect(studio.button(/^Use these ranges and compute/)).toBeVisible();
  await studio.run();
  await expect(page.getByText("A guess from your table")).toHaveCount(0);
  const before = values(await studio.results(), "pce", "S1");

  await page.getByLabel("Lowest value of Temperature (°C)").fill("70");
  await expect(studio.button("CSV"), "old results go away").toHaveCount(0);
  await expect(page.getByText("Set by you")).toHaveCount(1);
  await expect(page.getByText(/have a value of Temperature \(°C\) outside the range/)).toBeVisible();
  await studio.run();
  expect(values(await studio.results(), "pce", "S1")[0]).not.toBeCloseTo(before[0], 3);

  await page.getByLabel("Lowest value of pH").fill("9");
  await expect(studio.compute).toBeDisabled();
  await expect(page.getByText(/lowest value must be below/).first()).toBeVisible();
});

test("own data: a corrected copy of the file keeps the ranges, and can be dropped anywhere", async ({ studio, page }) => {
  const broken = labTable();
  broken[5][2] = "";
  await studio.drop(file("lab.csv", toText(broken)));
  await page.getByLabel("Lowest value of pH").fill("5");
  await page.evaluate((text) => {
    const data = new DataTransfer();
    data.items.add(new File([text], "lab-fixed.csv"));
    document.body.dispatchEvent(new DragEvent("drop", { dataTransfer: data, bubbles: true, cancelable: true }));
  }, toText(lab));
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("lab-fixed.csv");
  await expect(page.getByText(/cannot be used/)).toHaveCount(0);
  await expect(page.getByLabel("Lowest value of pH")).toHaveValue("5");
});

test("own data: roles can be changed, and a bad choice is explained", async ({ studio, page }) => {
  await studio.drop(file("lab.csv", toText(lab)));
  await page.getByLabel("Use of Yield (%)").selectOption("ignore");
  await expect(studio.alerts).toContainText("Choose at least one output column.");
  await page.getByLabel("Use of Operator").selectOption("output");
  await expect(studio.alerts).toContainText('"Operator" does not hold numbers.');
  await expect(studio.compute).toBeDisabled();
});

test("own data: several outputs over time", async ({ studio, page }) => {
  const rows = lab.slice(1).map((r) => [r[2], r[3], Number(r[7]), Number(r[7]) * 2, Number(r[3]) * 5]);
  await studio.drop(file("t.csv", toText([["a", "b", "y_t10", "y_t2.5", "z"], ...rows])));
  await expect(studio.summary("Outputs")).toHaveText("y_t10, y_t2.5, z");
  await studio.chooseMethods(["Borgonovo"]);
  await studio.run();
  await expect(page.getByLabel("Time", { exact: true }).locator("option")).toHaveText(["2.5", "10"]);
  await page.getByLabel("Time", { exact: true }).selectOption("10");
  await expect(page.getByRole("heading", { name: "What moves y_t10" })).toBeVisible();
  await page.getByLabel("Output", { exact: true }).selectOption("z");
  await expect(page.getByLabel("Time", { exact: true })).toHaveCount(0);
});

test("own data: a pasted table", async ({ studio, page }) => {
  await page.evaluate((text) => {
    const data = new DataTransfer();
    data.setData("text/plain", text);
    document.body.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, toText(lab, "\t"));
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Pasted table");
  await expect(studio.summary("Inputs")).toHaveText(LAB_INPUTS);
});

for (const [name, upload, message] of [
  ["old Excel format", file("a.xls", "x"), /save it as \.xlsx/],
  ["pickle", file("a.pkl", "x"), /can run code/],
  ["empty file", file("a.csv", ""), /empty/],
  ["broken workbook", file("a.xlsx", "PK\u0003\u0004 not a zip"), /./],
] as const) {
  test(`own data: ${name} is refused with a reason`, async ({ studio }) => {
    await studio.drop(upload);
    await expect(studio.alerts).toContainText(message);

    // The next good file clears it.
    await studio.drop(file("lab.csv", toText(lab)));
    await expect(studio.summary("Outputs")).toHaveText("Yield (%)");
    await expect(studio.alerts).toHaveCount(0);
  });
}

test("own data: order 0 cannot run", async ({ studio, page }) => {
  await studio.drop(file("lab.csv", toText(lab)));
  await page.getByLabel("Polynomial order").fill("0");
  await expect(studio.compute).toBeDisabled();
  await expect(page.getByText(/must be a whole number of 1 or more/)).toBeVisible();
});

interface Golden {
  x: number[][];
  y: number[];
  expected: Record<string, number[]>;
  tolerance: { rtol: number; atol: number };
  config: { order?: number };
}

const GOLDENS: [string, string, Record<string, string>][] = [
  ["PCE", "pce", { S1: "S1", ST: "ST" }],
  ["Shapley", "shapley", { Sh: "Sh" }],
  ["Borgonovo", "borgonovo", { delta: "delta", S1: "S1" }],
  ["PAWN", "pawn", { PAWN: "pawn" }],
];

for (const [title, method, labels] of GOLDENS) {
  test(`own data: ${title} gives the same numbers as the Python package`, async ({ studio, page }) => {
    // SAFETY: the golden files are part of this repository and have this shape.
    const golden = JSON.parse(await readFile(`../goldens/v1.1.0/${method}.json`, "utf8")) as Golden;
    await studio.drop(file("golden.csv", toText([["x1", "x2", "x3", "y"], ...golden.x.map((r, i) => [...r, golden.y[i]])])));

    for (const name of ["x1", "x2", "x3"]) {
      await page.getByLabel(`Lowest value of ${name}`).fill(String(-Math.PI));
      await page.getByLabel(`Highest value of ${name}`).fill(String(Math.PI));
    }

    if (golden.config.order) await page.getByLabel("Polynomial order").fill(String(golden.config.order));
    await studio.chooseMethods([title]);
    await studio.run();
    const rows = await studio.results();

    for (const [index, key] of Object.entries(labels)) {
      const { rtol, atol } = golden.tolerance;
      const want = golden.expected[key];
      values(rows, method, index).forEach((got, i) =>
        expect(Math.abs(got - want[i]), `${title} ${index}[${i}]: ${got} against ${want[i]}`).toBeLessThanOrEqual(atol + rtol * Math.abs(want[i])),
      );
    }
  });
}

test("own data: summary rows and columns that are easy to misread are pointed out", async ({ studio, page }) => {
  const rows = lab.slice(1, 60).map((r, i) => [i + 1, r[2], r[3], r[7]]);
  await studio.drop(file("s.csv", toText([["Sample", "Flow", "EC50", "Pressure"], ...rows, ["Average", 75, 1.5, 60]])));
  await expect(page.getByRole("checkbox", { name: /Leave this row out/ })).toBeVisible();
  await expect(studio.summary("Ignored")).toHaveText("Sample");
  await expect(page.getByText(/Pressure/).first()).toBeVisible();
});
