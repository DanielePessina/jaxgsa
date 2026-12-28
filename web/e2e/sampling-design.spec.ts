/** "I have a model to run elsewhere": make a sampling design, fill it in, bring it back. */

import { readXlsx, writeXlsx } from "hucre/xlsx";
import { expect, expectClose, file, fromText, inputsOf, ISHIGAMI, ishigami, seededRandom, shuffled, Studio, test, toText, values, type Grid } from "./helpers";

type Method = "Random sample" | "Sobol" | "Morris" | "Kucherenko" | "eFAST";

/** Describe the Ishigami problem by hand and make a sampling design. */
async function makeStudy(studio: Studio, method: Method, size?: [string, string]): Promise<void> {
  const { page } = studio;
  await studio.button("Generate a sampling design").click();

  for (const i of [1, 2, 3]) {
    if (i > 1) await studio.button("Add an input").click();
    await page.getByLabel(`Name of input ${i}`).fill(`x${i}`);
    await page.getByLabel(`Lowest value of x${i}`).fill(String(-Math.PI));
    await page.getByLabel(`Highest value of x${i}`).fill(String(Math.PI));
  }

  await page.getByLabel("Name of result 1").fill("Yield (%)");
  await page.getByRole("radio", { name: new RegExp(`^${method}`) }).check();

  if (size) await page.getByLabel(size[0]).fill(size[1]);
  await studio.button("Generate the design").click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(method === "Random sample" ? method : `${method} sampling design`);
}

const takeCsv = async (studio: Studio): Promise<Grid> =>
  fromText((await studio.download(() => studio.button("CSV").click())).bytes.toString("utf8"));

/** Run the model for every row, as a user would in other software. */
function fill(table: Grid): Grid {
  return [table[0], ...table.slice(1).map((r) => [...r.slice(0, 4), ishigami(r.slice(1, 4).map(Number))])];
}

const CASES: [Method, [string, string] | undefined, string, number, string[]][] = [
  ["Sobol", ["Base samples", "4096"], "ST", 0.03, ["Sobol", "PCE", "Shapley", "Borgonovo", "PAWN", "Optimal transport"]],
  ["Kucherenko", ["Runs to aim for", "20000"], "ST", 0.06, ["Kucherenko", "PCE", "Shapley", "Borgonovo", "PAWN", "Optimal transport"]],
  ["eFAST", ["Points per input", "1025"], "S1", 0.03, ["eFAST"]],
  ["Morris", undefined, "mu*", Infinity, ["Morris"]],
];

for (const [method, size, index, tolerance, tabs] of CASES) {
  test(`sampling design: ${method}, filled in elsewhere and returned in another order`, async ({ studio }) => {
    await makeStudy(studio, method, size);
    const [head, ...rows] = fill(await takeCsv(studio));
    expect(head).toEqual(["run_id", "x1", "x2", "x3", "Yield (%)"]);

    await studio.open(file("back.csv", toText([head, ...shuffled(rows, seededRandom(2))])));
    const results = await studio.results();
    expect(inputsOf(results)).toEqual(["x1", "x2", "x3"]);
    expect(await studio.methods()).toEqual(tabs);

    const got = values(results, method.toLowerCase(), index);
    expect(got).toHaveLength(3);
    expect(got.every(Number.isFinite)).toBe(true);

    if (index === "S1" || index === "ST") expectClose(got, ISHIGAMI[index], tolerance, `${method} ${index}`);
    studio.expectClean();
  });
}

test("sampling design: the Excel file reopens the study in a new browser", async ({ studio, browser }) => {
  await makeStudy(studio, "Sobol");
  const { bytes, name } = await studio.download(() => studio.button("Excel").click());
  expect(name).toBe("runs.xlsx");

  // A clean browser profile: nothing is remembered there.
  const context = await browser.newContext({ baseURL: studio.page.url(), acceptDownloads: true });
  const other = new Studio(await context.newPage());
  await other.page.goto("/");
  await other.open({ name, mimeType: "application/octet-stream", buffer: bytes });
  await expect(other.alerts).toContainText("The result column is still empty.");

  const book = await readXlsx(new Uint8Array(bytes));
  const [runs, about] = book.sheets;
  const rows = runs.rows.map((r, i) => (i === 0 ? r : [...r.slice(0, 4), ishigami(r.slice(1, 4).map(Number))]));
  const back = await writeXlsx({ sheets: [{ name: runs.name, rows }, { name: about.name, rows: about.rows }] });
  await other.open({ name: "runs-done.xlsx", mimeType: "application/octet-stream", buffer: Buffer.from(back) });
  await expect(other.sampling).toHaveText(/^Rows: Sobol design, \d+ runs$/);
  expect(values(await other.results(), "sobol", "ST")[0]).toBeGreaterThan(0.3);
  other.expectClean();
  await context.close();
});

test("sampling design: a plain CSV returns to the study this browser remembers", async ({ studio }) => {
  await makeStudy(studio, "Morris");
  const filled = fill(await takeCsv(studio));
  await studio.restart();
  await studio.open(file("back.csv", toText(filled)));
  await expect(studio.sampling).toHaveText(/^Rows: Morris design, \d+ runs$/);
  expect(values(await studio.results(), "morris", "mu*")).toHaveLength(3);

  // Another table without run numbers is an ordinary one.
  await studio.open(file("other.csv", toText([["a", "b", "c"], ...filled.slice(1).map((r) => r.slice(1, 4))])));
  await expect(studio.counts).toContainText("2 inputs, 1 output");
});

test("sampling design: changed input values are reported, and the table can be read without the study", async ({ studio }) => {
  await makeStudy(studio, "Sobol");
  const filled = fill(await takeCsv(studio));
  filled[4][2] = Number(filled[4][2]) + 0.5;
  await studio.open(file("back.csv", toText(filled)));
  await expect(studio.alerts).toContainText("1 run has different inputs from the study.");
  await expect(studio.page.getByRole("tab")).toHaveCount(0);
  await studio.button("Read it as an ordinary table").click();
  await expect(studio.counts).toContainText("3 inputs, 1 output");
  // The studio cannot tell which run is wrong, but it still sees the pattern of the design.
  await expect(studio.sampling).toContainText("design made elsewhere");
  await studio.button("Take the rows as a random sample").click();
  await studio.done();
});

test("sampling design: missing runs leave only the methods that accept any random sample", async ({ studio }) => {
  await makeStudy(studio, "Sobol");
  const filled = fill(await takeCsv(studio));
  filled.splice(10, 3);
  filled[2][4] = "failed";
  await studio.open(file("back.csv", toText(filled)));
  await expect(studio.alerts).toContainText(/4 runs of \d+ have no usable result: 1, 9, 10, 11\..*Sobol needs every run\./);
  await studio.button("Leave them out").click();
  const rows = await studio.results();
  expect(new Set(rows.map((r) => r.method))).toEqual(new Set(["pce", "shapley", "borgonovo", "pawn", "optimal_transport"]));
  await studio.openBox();
  await expect(studio.reasons).toContainText("Sobol: a result for every run is required.");
});

for (const method of ["Morris", "eFAST"] as const) {
  test(`sampling design: missing runs of ${method} must run again, because no other method can use the rest`, async ({ studio }) => {
    await makeStudy(studio, method);
    const filled = fill(await takeCsv(studio));
    filled[2][4] = "failed";
    await studio.open(file("back.csv", toText(filled)));
    await expect(studio.alerts).toContainText(`${method} needs every run. Run it again, because no other method can use the rows of this design.`);
    await expect(studio.button(/^Leave/)).toHaveCount(0);
  });
}

test("sampling design: without run_id and inputs, the row order needs a promise", async ({ studio }) => {
  await makeStudy(studio, "Morris");
  const filled = fill(await takeCsv(studio));
  await studio.open(file("y.csv", toText(filled.map((r) => [r[4]]))));
  await expect(studio.alerts).toContainText("cannot check which row belongs to which run");
  await studio.button("The order is the same").click();
  await studio.done();
});

test("sampling design: the form explains what is missing and takes inputs pasted from Excel", async ({ studio, page }) => {
  await studio.button("Generate a sampling design").click();
  await studio.button("Generate the design").click();
  await expect(page.getByText("Give this a name.")).toHaveCount(2);

  await page.getByLabel("Name of input 1").evaluate((el, text) => {
    const data = new DataTransfer();
    data.setData("text/plain", text);
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, "Input\tLow\tHigh\nFlow, inlet\t1,5\t2,5\nPressure\t10\t20\n");
  await expect(page.getByLabel("Name of input 1")).toHaveValue("Flow, inlet");
  await expect(page.getByLabel("Lowest value of Flow, inlet")).toHaveValue("1.5");
  await expect(page.getByLabel("Name of input 2")).toHaveValue("Pressure");

  await page.getByLabel("Name of result 1").fill("pressure");
  await page.getByRole("radio", { name: /^Sobol/ }).check();
  await page.getByLabel("Base samples").fill("100");
  await studio.button("Generate the design").click();
  await expect(page.getByText('"pressure" is used twice.')).toBeVisible();
  await expect(page.getByText(/must be a power of 2/)).toBeVisible();
  await page.getByLabel("Name of result 1").fill("y");
  await page.getByLabel("Base samples").fill("64");
  await studio.button("Generate the design").click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Sobol sampling design");
});

test("sampling design: normal inputs with limits, and the methods that cannot use them", async ({ studio, page }) => {
  await studio.button("Generate a sampling design").click();
  await studio.choose("Fill in an example", "Linear");
  await page.getByRole("radio", { name: /^Sobol/ }).check();
  await studio.choose("Distribution of x1", "Normal");
  await page.getByLabel("Mean of x1").fill("0.5");
  await page.getByLabel("Variance of x1").fill("0.04");
  await page.getByLabel("Lower limit of x1").fill("0");
  await page.getByLabel("Upper limit of x1").fill("1");
  await studio.button("Generate the design").click();
  const table = await takeCsv(studio);
  await studio.open(file("back.csv", toText([table[0], ...table.slice(1).map((r) => [...r.slice(0, 4), Number(r[1]) + 2 * Number(r[2]) + 3 * Number(r[3])])])));
  await studio.done();
  expect(await studio.methods()).toEqual(["Sobol", "Borgonovo", "PAWN", "Optimal transport"]);
  await studio.openBox();
  await expect(studio.reasons).toContainText("PCE and Shapley: a normal distribution with limits is not supported here");
});

for (const method of ["Sobol", "eFAST", "Morris"] as const) {
  test(`sampling design: a plain ${method} CSV in a new browser is not taken as a random sample without a word`, async ({ studio, browser }) => {
    await makeStudy(studio, method);
    const filled = fill(await takeCsv(studio));

    const context = await browser.newContext({ baseURL: studio.page.url(), acceptDownloads: true });
    const other = new Studio(await context.newPage());
    await other.page.goto("/");
    await other.open(file("back.csv", toText(filled)));
    await expect(other.alerts).toHaveCount(0);
    await expect(other.counts).toContainText("3 inputs, 1 output");

    if (method === "eFAST") {
      // Its rows show no pattern, so only run_id gives a hint.
      await expect(other.grid).toBeVisible();
      await other.page.getByRole("button", { name: /note/ }).click();
      await expect(other.page.getByText(/not a random sample, so these results can be wrong/)).toBeVisible();
    } else if (method === "Sobol") {
      await other.done();
      await expect(other.sampling).toHaveText(/^Rows: Sobol design, \d+ base points\s*$/);
      expect(await other.methods()).toContain("Sobol");
    } else {
      await expect(other.page.getByRole("heading", { name: "These rows look like a design for one method" })).toBeVisible();
      await expect(other.page.getByText(/^Only one input changes in \d+ of \d+ rows/)).toBeVisible();
      await expect(other.grid).toHaveCount(0);
    }

    other.expectClean();
    await context.close();
  });
}

test("sampling design: the form warns for an odd number of Morris levels", async ({ studio, page }) => {
  await studio.button("Generate a sampling design").click();
  await page.getByRole("radio", { name: /^Morris/ }).check();
  await page.getByLabel("Levels per input").fill("3");
  await expect(page.getByText(/Levels per input is odd \(3\)/)).toBeVisible();
  await page.getByLabel("Levels per input").fill("4");
  await expect(page.getByText(/Levels per input is odd/)).toHaveCount(0);
});

test("sampling design: a random sample has the runs and the seed of the form, and serves every method for any table", async ({ studio, page }) => {
  await makeStudy(studio, "Random sample", ["Random seed", "3"]);
  await studio.button("Generate a sampling design").click();
  await page.getByLabel("Runs", { exact: true }).fill("2000");
  await studio.button("Generate the design").click();
  await expect(studio.sampling).toHaveText("Rows: random sample, 2,000 runs");
  const [head, ...rows] = fill(await takeCsv(studio));
  expect(rows).toHaveLength(2000);

  for (const j of [1, 2, 3]) {
    const mean = rows.reduce((sum, r) => sum + Number(r[j]), 0) / rows.length;
    expect(Math.abs(mean), "the middle of the range").toBeLessThan(0.15);
    expect(rows.every((r) => Math.abs(Number(r[j])) <= Math.PI)).toBe(true);
  }

  // Runs without a result: the rest is still a random sample.
  rows[7][4] = "failed";
  const back = file("back.csv", toText([head, ...shuffled(rows.slice(0, 1990), seededRandom(2))]));
  await studio.restart();
  await studio.open(back);
  await expect(studio.alerts).toContainText("11 runs of 2,000 have no usable result: 7, 1990");
  await expect(studio.alerts).toContainText("The other runs are still a random sample.");
  await studio.button("Leave them out").click();
  const results = await studio.results();
  expect(await studio.methods()).toEqual(["PCE", "Shapley", "Borgonovo", "PAWN", "Optimal transport"]);
  // The polynomial of order 3 misses a part of this function, but not the order of the inputs.
  expectClose(values(results, "borgonovo", "S1"), ISHIGAMI.S1, 0.08, "S1");
  await expect(page.getByText("About these results: 11 runs left out")).toBeVisible();
  studio.expectClean();
});
