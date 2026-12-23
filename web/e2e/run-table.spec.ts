/** "I have a model to run elsewhere": make a run table, fill it in, bring it back. */

import { readXlsx, writeXlsx } from "hucre/xlsx";
import { expect, expectClose, file, fromText, ISHIGAMI, ishigami, seededRandom, shuffled, Studio, test, toText, values, type Grid } from "./helpers";

type Method = "Sobol" | "Morris" | "Kucherenko" | "eFAST";

/** Describe the Ishigami problem by hand and make a run table. */
async function makeRunTable(studio: Studio, method: Method, size?: [string, string]): Promise<Grid> {
  const { page } = studio;
  await studio.button("Describe my inputs").click();

  for (const i of [1, 2, 3]) {
    if (i > 1) await studio.button("Add an input").click();
    await page.getByLabel(`Name of input ${i}`).fill(`x${i}`);
    await page.getByLabel(`Lowest value of x${i}`).fill(String(-Math.PI));
    await page.getByLabel(`Highest value of x${i}`).fill(String(Math.PI));
  }

  await page.getByLabel("Name of result 1").fill("Yield (%)");
  await page.getByRole("radio", { name: new RegExp(`^${method}`) }).check();

  if (size) await page.getByLabel(size[0]).fill(size[1]);
  await studio.button("Make the run table").click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(`${method} run table`);
  const { bytes } = await studio.download("CSV");

  return fromText(bytes.toString("utf8"));
}

/** Run the model for every row, as a user would in other software. */
function fill(table: Grid): Grid {
  return [table[0], ...table.slice(1).map((r) => [...r.slice(0, 4), ishigami(r.slice(1, 4).map(Number))])];
}

const CASES: [Method, [string, string] | undefined, string, number][] = [
  ["Sobol", ["Base samples (a power of 2)", "4096"], "ST", 0.03],
  ["Kucherenko", ["Runs to aim for", "20000"], "ST", 0.06],
  ["eFAST", ["Points per input", "1025"], "S1", 0.03],
  ["Morris", undefined, "mu*", Infinity],
];

for (const [method, size, index, tolerance] of CASES) {
  test(`run table: ${method}, filled in elsewhere and returned in another order`, async ({ studio, page }) => {
    const filled = fill(await makeRunTable(studio, method, size));
    const [head, ...rows] = filled;
    expect(head).toEqual(["run_id", "x1", "x2", "x3", "Yield (%)"]);

    await studio.drop(file("back.csv", toText([head, ...shuffled(rows, seededRandom(2))])));
    await expect(studio.summary("Inputs")).toHaveText("x1, x2, x3");
    await expect(studio.summary("Outputs")).toHaveText("Yield (%)");
    await studio.run();
    await expect(studio.alerts).toHaveCount(0);

    const got = values(await studio.results(), method.toLowerCase(), index);
    expect(got).toHaveLength(3);
    expect(got.every(Number.isFinite)).toBe(true);

    if (index === "S1" || index === "ST") expectClose(got, ISHIGAMI[index], tolerance, `${method} ${index}`);
    await expect(page.getByRole("img", { name: new RegExp(`${method} indices`) })).toBeVisible();
    studio.expectClean();
  });
}

test("run table: the Excel file reopens the study in a new browser", async ({ studio, browser }) => {
  await makeRunTable(studio, "Sobol");
  const { bytes, name } = await studio.download("Excel");
  expect(name).toBe("runs.xlsx");

  // A clean browser profile: nothing is remembered there.
  const context = await browser.newContext({ baseURL: studio.page.url(), acceptDownloads: true });
  const other = new Studio(await context.newPage());
  await other.page.goto("/");
  await other.drop({ name, mimeType: "application/octet-stream", buffer: bytes });
  await expect(other.alerts).toContainText("The result column is still empty.");

  const book = await readXlsx(new Uint8Array(bytes));
  const [runs, about] = book.sheets;
  const rows = runs.rows.map((r, i) => (i === 0 ? r : [...r.slice(0, 4), ishigami(r.slice(1, 4).map(Number))]));
  const back = await writeXlsx({ sheets: [{ name: runs.name, rows }, { name: about.name, rows: about.rows }] });
  await other.drop({ name: "runs-done.xlsx", mimeType: "application/octet-stream", buffer: Buffer.from(back) });
  await expect(other.page.getByText("Sobol study: 3 inputs")).toBeVisible();
  await other.run();
  expect(values(await other.results(), "sobol", "ST")[0]).toBeGreaterThan(0.3);
  other.expectClean();
  await context.close();
});

test("run table: a plain CSV returns to the study this browser remembers", async ({ studio, page }) => {
  const filled = fill(await makeRunTable(studio, "Morris"));
  await page.reload();
  await studio.button("Continue the Morris study (3 inputs)").click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Morris run table");
  await studio.drop(file("back.csv", toText(filled)));
  await studio.run();
  expect(values(await studio.results(), "morris", "mu*")).toHaveLength(3);
});

test("run table: changed input values are reported and block the run", async ({ studio }) => {
  const filled = fill(await makeRunTable(studio, "Sobol"));
  filled[4][2] = Number(filled[4][2]) + 0.5;
  await studio.drop(file("back.csv", toText(filled)));
  await expect(studio.alerts).toContainText("1 run has different inputs from the study.");
  await expect(studio.compute).toBeDisabled();
});

test("run table: missing runs leave only the methods that accept any rows", async ({ studio, page }) => {
  const filled = fill(await makeRunTable(studio, "Sobol"));
  filled.splice(10, 3);
  filled[2][4] = "failed";
  await studio.drop(file("back.csv", toText(filled)));
  await expect(page.getByText(/^4 runs of \d+ have no usable result: 1, 9, 10, 11\. Sobol needs every run\.$/)).toBeVisible();
  await expect(studio.compute).toBeDisabled();
  await page.getByRole("checkbox", { name: /Leave these runs out/ }).check();
  await studio.chooseMethods(["Borgonovo"]);
  await studio.run();
  const rows = await studio.results();
  expect(new Set(rows.map((r) => r.method))).toEqual(new Set(["borgonovo"]));
});

test("run table: without run_id and inputs, the row order needs a promise", async ({ studio, page }) => {
  const filled = fill(await makeRunTable(studio, "Morris"));
  await studio.drop(file("y.csv", toText(filled.map((r) => [r[4]]))));
  await expect(studio.compute).toBeDisabled();
  await page.getByRole("checkbox", { name: /same order as in the run table/ }).check();
  await studio.run();
});

test("run table: extra methods can use the same runs", async ({ studio, page }) => {
  await studio.drop(file("back.csv", toText(fill(await makeRunTable(studio, "Sobol")))));
  await page.getByRole("checkbox", { name: "Borgonovo" }).check();
  await studio.run();
  expect(new Set((await studio.results()).map((r) => r.method))).toEqual(new Set(["sobol", "borgonovo"]));
});

test("run table: the form explains what is missing and takes inputs pasted from Excel", async ({ studio, page }) => {
  await studio.button("Describe my inputs").click();
  await expect(studio.button("Make the run table")).toBeDisabled();
  await expect(page.getByText("Give every input and every result a name.")).toBeVisible();

  await page.getByLabel("Name of input 1").evaluate((el, text) => {
    const data = new DataTransfer();
    data.setData("text/plain", text);
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, "Input\tLow\tHigh\nFlow, inlet\t1,5\t2,5\nPressure\t10\t20\n");
  await expect(page.getByLabel("Name of input 1")).toHaveValue("Flow, inlet");
  await expect(page.getByLabel("Lowest value of Flow, inlet")).toHaveValue("1.5");
  await expect(page.getByLabel("Name of input 2")).toHaveValue("Pressure");

  await page.getByLabel("Name of result 1").fill("pressure");
  await expect(page.getByText('"pressure" is used twice.', { exact: false })).toBeVisible();
  await page.getByLabel("Name of result 1").fill("y");
  await page.getByRole("radio", { name: /^Sobol/ }).check();
  await page.getByLabel("Base samples (a power of 2)").fill("100");
  await expect(studio.button("Make the run table")).toBeDisabled();
  await page.getByLabel("Base samples (a power of 2)").fill("64");
  await expect(studio.button("Make the run table")).toBeEnabled();
});

test("run table: normal inputs with limits, and the methods that cannot use them", async ({ studio, page }) => {
  await studio.button("Describe my inputs").click();
  await page.getByLabel("Start from an example").selectOption("linear");
  await page.getByLabel("Distribution of x1").selectOption("gaussian");
  await page.getByLabel("Mean of x1").fill("0.5");
  await page.getByLabel("Variance of x1").fill("0.04");
  await page.getByLabel("Lower limit of x1").fill("0");
  await page.getByLabel("Upper limit of x1").fill("1");
  await page.getByRole("radio", { name: /^Sobol/ }).check();
  await studio.button("Make the run table").click();
  const table = fromText((await studio.download("CSV")).bytes.toString("utf8"));
  const back = [table[0], ...table.slice(1).map((r) => [...r.slice(0, 4), Number(r[1]) + 2 * Number(r[2]) + 3 * Number(r[3])])];
  await studio.drop(file("back.csv", toText(back)));
  await expect(page.getByRole("checkbox", { name: "PCE" })).toBeDisabled();
  await expect(page.getByRole("checkbox", { name: "PAWN" })).toBeEnabled();
  await studio.run();
});
