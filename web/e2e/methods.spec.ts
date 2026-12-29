/** The box that turns methods on and off, the work behind it, and how the rows were sampled. */

import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { readXlsx } from "hucre/xlsx";
import efastGolden from "../src/tables/efast-tables.golden.json" with { type: "json" };
import golden from "../src/tables/sobol-tables.golden.json" with { type: "json" };
import { expect, expectClose, file, labTable, seededRandom, test, toText, values, type Grid, type Studio } from "./helpers";

/** One calculation, as its worker saw it. */
interface Work {
  kind: string;
  method: string;
  outputs: string[];
  ended: boolean;
}

declare global {
  interface Window {
    work: Work[];
    /** "run pawn", or "run pawn Purity" for one output. Such work gets no answer until `release`. */
    held: string[];
    release: () => void;
  }
}

/**
 * Note every worker on the lab table, and hold those that `held` names. Then open that table with a second output.
 * The intervals of the example can still start until the table opens, and do not count.
 */
async function watched(studio: Studio, held: string[] = []): Promise<void> {
  await studio.done();
  const table = labTable();
  await studio.page.evaluate(([names, rows]) => {
    const Real = window.Worker;
    let waiting: (() => void)[] = [];
    window.work = [];
    window.held = names;
    window.release = () => {
      window.held = [];

      for (const go of waiting) go();
      waiting = [];
    };

    window.Worker = class extends Real {
      note: Work | null = null;
      override postMessage(message: { kind: string; job?: { methods: string[]; y: { rowCount: number; columns: { output: string }[] } } }) {
        if (message.job?.y.rowCount !== rows) return super.postMessage(message);

        const note = { kind: message.kind, method: message.job.methods[0], outputs: message.job.y.columns.map((c) => c.output), ended: false };
        this.note = note;
        window.work.push(note);
        const name = `${note.kind} ${note.method}`;

        if (window.held.includes(name) || note.outputs.some((o) => window.held.includes(`${name} ${o}`))) waiting.push(() => !note.ended && super.postMessage(message));
        else super.postMessage(message);
      }
      override terminate() {
        if (this.note) this.note.ended = true;
        super.terminate();
      }
    };
  }, [held, table.length - 1] as const);
  await studio.open(file("lab.csv", toText(table.map((r, i) => [...r, i === 0 ? "Purity" : Number(r[2]) * Number(r[5])]))));
  await studio.openBox();
}

const work = (page: Page, kind: string, method: string) =>
  page.evaluate(([k, m]) => window.work.filter((w) => w.kind === k && w.method === m), [kind, method]);

const release = (page: Page) => page.evaluate(() => window.release());

const withInterval = (studio: Studio, method: string) => studio.grid.locator(`[role="meter"][aria-label*="${method}"][aria-valuetext*="95% interval"]`);

/** All results and all intervals of the output on screen, and no worker that still computes. */
async function settled(studio: Studio, columns = 5): Promise<void> {
  await studio.done();
  await expect(studio.grid.locator('[role="meter"][aria-valuetext*="95% interval"]')).toHaveCount(4 * columns, { timeout: 40_000 });
  await expect.poll(() => studio.page.evaluate(() => window.work.filter((w) => !w.ended).length)).toBe(0);
}

test("methods: off while it runs ends its worker, and on again starts it from the beginning", async ({ studio, page }) => {
  await watched(studio, ["run pawn"]);
  await expect.poll(async () => (await work(page, "run", "pawn")).length).toBe(2);
  await studio.chip("PAWN").click();
  await expect(studio.chip("PAWN")).toHaveAttribute("aria-pressed", "false");
  expect(await studio.methods()).toEqual(["PCE", "Shapley", "Borgonovo", "Optimal transport"]);
  expect((await work(page, "run", "pawn")).every((w) => w.ended)).toBe(true);
  await studio.done();

  await release(page);
  await studio.chip("PAWN").click();
  await settled(studio);
  expect(await work(page, "run", "pawn")).toHaveLength(4);
  expect(await studio.methods()).toEqual(["PCE", "Shapley", "Borgonovo", "PAWN", "Optimal transport"]);
  await expect(studio.alerts).toHaveCount(0);
  studio.expectClean();
});

test("methods: off while its intervals run ends them too, and keeps the finished results", async ({ studio, page }) => {
  await watched(studio, ["intervals borgonovo"]);
  await expect.poll(async () => (await work(page, "intervals", "borgonovo")).length).toBeGreaterThan(0);
  await studio.chip("Borgonovo").click();
  expect((await work(page, "intervals", "borgonovo")).every((w) => w.ended)).toBe(true);
  const before = (await work(page, "intervals", "borgonovo")).length;
  await release(page);
  await studio.chip("Borgonovo").click();
  await settled(studio);
  expect(await work(page, "run", "borgonovo"), "the results are not computed again").toHaveLength(2);
  expect(await work(page, "intervals", "borgonovo")).toHaveLength(before + 2);
});

test("methods: off while it waits for a place takes it out of the queue", async ({ studio, page }) => {
  await watched(studio, ["run pce", "run borgonovo"]);
  await expect.poll(async () => (await work(page, "run", "borgonovo")).length).toBeGreaterThan(0);
  expect(await work(page, "run", "optimal_transport")).toHaveLength(0);
  await studio.chip("Optimal transport").click();
  await release(page);
  await settled(studio, 4);
  expect(await work(page, "run", "optimal_transport")).toHaveLength(0);
  expect(await work(page, "intervals", "optimal_transport")).toHaveLength(0);
});

test("methods: off after it finished keeps results and intervals until the table changes", async ({ studio, page }) => {
  await watched(studio);
  await settled(studio);
  const count = () => page.evaluate(() => window.work.length);
  const [before, text] = [await count(), await studio.grid.textContent()];
  await page.clock.install();

  await studio.chip("Borgonovo").click();
  await studio.chip("PAWN").click();
  await expect(studio.grid).not.toContainText("PAWN");
  // Longer than an unused result lives in general.
  await page.clock.fastForward("10:00");
  await studio.chip("Borgonovo").click();
  await studio.chip("PAWN").click();
  await expect(withInterval(studio, "PAWN")).toHaveCount(4);
  await expect(studio.grid).toHaveText(text ?? "");
  // Work that starts would show after the pause for an edit.
  await page.clock.fastForward("00:02");
  expect(await count(), "no new worker").toBe(before);

  // Another range and back: the old results are gone, so they are computed again.
  await studio.column("pH");
  const low = page.getByLabel("Lowest value");
  const old = await low.inputValue();
  await low.fill("5");
  await studio.closePopover();
  await settled(studio);
  const between = (await work(page, "run", "pawn")).length;
  await studio.column("pH");
  await low.fill(old);
  await studio.closePopover();
  await expect.poll(async () => (await work(page, "run", "pawn")).length).toBe(between + 2);
});

test("methods: an output that finished stays when its method goes off and on", async ({ studio, page }) => {
  await watched(studio, ["run pawn Purity"]);
  await expect(studio.grid.getByRole("meter", { name: /PAWN/ })).toHaveCount(4);
  await expect.poll(async () => (await work(page, "run", "pawn")).length).toBe(2);
  await studio.chip("PAWN").click();
  await release(page);
  await studio.chip("PAWN").click();
  await settled(studio);
  expect((await work(page, "run", "pawn")).map((w) => w.outputs[0]).sort()).toEqual(["Purity", "Purity", "Yield (%)"]);
});

test("methods: PCE and Shapley share a fit, and one of them off leaves the other alone", async ({ studio, page }) => {
  await watched(studio, ["run pce"]);
  await expect.poll(async () => (await work(page, "run", "pce")).length).toBe(2);
  await studio.chip("PCE").click();
  expect((await work(page, "run", "pce")).some((w) => w.ended), "the fit goes on").toBe(false);
  await release(page);
  await settled(studio, 4);
  expect(await studio.methods()).toEqual(["Shapley", "Borgonovo", "PAWN", "Optimal transport"]);
  const before = await page.evaluate(() => window.work.length);

  await studio.chip("PCE").click();
  await expect(withInterval(studio, "PCE")).toHaveCount(4);
  await studio.chip("Shapley").click();
  await studio.chip("Shapley").click();
  await expect(withInterval(studio, "Shapley")).toHaveCount(4);
  expect(await page.evaluate(() => window.work.length)).toBe(before);
});

test("methods: PCE and Shapley both off end their fit", async ({ studio, page }) => {
  await watched(studio, ["run pce"]);
  await expect.poll(async () => (await work(page, "run", "pce")).length).toBe(2);
  await studio.chip("PCE").click();
  await studio.chip("Shapley").click();
  expect((await work(page, "run", "pce")).every((w) => w.ended)).toBe(true);
});

test("methods: quick clicks leave one job, and the others do not start again", async ({ studio, page }) => {
  await watched(studio, ["run pawn"]);
  await expect.poll(async () => (await work(page, "run", "pawn")).length).toBe(2);
  await expect.poll(async () => (await work(page, "run", "optimal_transport")).filter((w) => w.ended).length).toBe(2);
  const rows = () => studio.grid.getByRole("row").allTextContents().then((r) => r.length);
  const place = await studio.grid.boundingBox();

  // Clicks inside the page, because clicks from outside can be further apart than the pause before work starts.
  await studio.chip("PAWN").evaluate(async (chip: HTMLElement) => {
    for (let i = 0; i < 6; i++) {
      chip.click();
      await new Promise((done) => setTimeout(done, 20));
    }
  });
  await expect(studio.chip("PAWN")).toHaveAttribute("aria-pressed", "true");
  await expect.poll(async () => (await work(page, "run", "pawn")).filter((w) => !w.ended).length).toBe(2);
  expect(await studio.grid.boundingBox()).toEqual(place);
  expect(await rows()).toBe(5);
  await release(page);
  await settled(studio);
  // One worker per output before the clicks, and one after.
  expect(await work(page, "run", "pawn")).toHaveLength(4);

  for (const other of ["pce", "borgonovo", "optimal_transport"]) expect(await work(page, "run", other), other).toHaveLength(2);
  await expect(studio.alerts).toHaveCount(0);
});

test("methods: the choice stays after a reload, and the page and the files follow it", async ({ studio, page }) => {
  await studio.openBox();

  for (const name of ["PCE", "PAWN", "Optimal transport"]) await studio.chip(name).click();
  await studio.restart();
  await expect(studio.chip("PCE")).toHaveAttribute("aria-pressed", "false");
  await expect(studio.box).toContainText("2 on, 7 off, 4 cannot use these rows");
  const rows = await studio.results();
  await expect(studio.ready).toHaveText("Results are ready for 2 methods.");
  expect(new Set(rows.map((r) => r.method))).toEqual(new Set(["shapley", "borgonovo"]));
  await expect(studio.grid.locator('th[aria-sort="descending"]')).toContainText("Shapley");

  await page.getByRole("radio", { name: "Rust" }).click();
  await studio.done();
  expect(await studio.methods()).toEqual(["Shapley", "Borgonovo"]);

  // A design adds its own method, and the choice for the others holds.
  await studio.example("Ishigami");
  await studio.done();
  expect(await studio.methods()).toEqual(["Sobol", "Shapley", "Borgonovo"]);

  for (const name of ["Sobol", "Shapley", "Borgonovo"]) await studio.chip(name).click();
  await expect(page.getByRole("heading", { name: "No method is on" })).toBeVisible();
  await expect(studio.button("Export")).toBeDisabled();
  await expect(page.getByRole("figure", { name: /against/ })).toBeVisible();
  studio.expectClean();
});

test("methods: a method that cannot use the table says why, for the mouse, the keyboard and a screen reader", async ({ studio, page }) => {
  await studio.done();
  await studio.openBox();
  const sobol = studio.chip("Sobol");
  await expect(sobol).toHaveAttribute("aria-disabled", "true");
  await expect(sobol).toHaveAccessibleDescription("Sobol, Kucherenko, eFAST and Morris: only for runs of a sampling design for that method.");
  await expect(studio.reasons).toBeVisible();
  await studio.chip("Rank").focus();
  await page.keyboard.press("Tab");
  await expect(sobol).toBeFocused();
  await page.keyboard.press("Enter");
  await sobol.click({ force: true });
  await expect(sobol).toHaveAttribute("aria-pressed", "false");
  expect(await studio.methods()).toHaveLength(5);
});

const COLUMNS = ["a", "b", "c", "y"];

const model = (x: number[]) => x[0] + 2 * x[1] * x[2];

/** A Saltelli table in the order of SALib, without run_id. */
function saltelli(base: number): Grid {
  const random = seededRandom(8);
  const draw = () => Array.from({ length: 3 }, () => Number(random().toFixed(5)));

  const rows = Array.from({ length: base }, () => [draw(), draw()]).flatMap(([a, b]) => [a, ...a.map((_, j) => a.map((v, k) => (k === j ? b[k] : v))), b]);

  return [COLUMNS, ...rows.map((x) => [...x, model(x)])];
}

/** The same table with one input value changed: row 14 of the file is a mixed row of the third base point. */
const damaged = (base: number): Grid => saltelli(base).map((r, i) => (i === 13 ? [r[0], 0.12345, ...r.slice(2)] : r));

/** The second-order design of SALib with 3 inputs, and its indices from Python. */
const SALIB = golden.find((t) => t.name === "SALib, second order, 3 inputs, 6 digits")!;

const salibGrid = (): Grid => [["x1", "x2", "x3", "y"], ...SALIB.x.map((x, i) => [...x, SALIB.y[i]])];

for (const engine of ["JAX", "Rust"] as const) {
  test(`rows: a Sobol design of SALib is recognised, and gives the indices of Python with ${engine}`, async ({ studio, page }) => {
    await page.getByRole("radio", { name: engine }).click();
    await studio.open(file("salib.csv", toText(salibGrid())));
    await studio.done();
    await expect(studio.sampling).toHaveText("Rows: Sobol design, 32 base points");
    const rows = await studio.results();
    expectClose(values(rows, "sobol", "S1"), SALIB.S1, 1e-9, "S1");
    expectClose(values(rows, "sobol", "ST"), SALIB.ST, 1e-9, "ST");
    await studio.about();
    await expect(page.getByText("Sobol uses 160 of 256 rows. The rest are for second-order indices.")).toBeVisible();
    await studio.method("Sobol");
    await expect(page.getByText("96 rows of this design are for second-order indices. Sobol does not use them here, and gives S1 and ST only.")).toBeVisible();
    const { sheets } = await readXlsx(new Uint8Array((await studio.export("Excel")).bytes));
    const about = sheets.find((sheet) => sheet.name === "About");
    expect(about?.rows.filter((row) => String(row[0]).startsWith("Rows")).map((row) => row.slice(0, 2))).toEqual([["Rows used", 160], ["Rows left out", 0], ["Rows for second-order indices, not used", 96]]);
    // Sobol does not use the ranges, so nothing is said about them.
    await expect(page.getByText(/a guess from your table/)).toHaveCount(0);
    studio.expectClean();
  });
}

test("rows: the other methods use the A and B rows of a Sobol design, and the user can take all rows as a random sample", async ({ studio, page }) => {
  await studio.open(file("salib.csv", toText(saltelli(100))));
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: Sobol design, 100 base points");
  expect(await studio.methods()).toContain("Sobol");
  expect(await studio.methods()).toHaveLength(6);
  await expect(page.getByRole("figure", { name: /against/ })).toContainText("200");
  await studio.about();
  await expect(page.getByText("Sobol uses all 500 rows. The other methods use the 200 independent rows, because the rest repeat their values.")).toBeVisible();
  await studio.sampling.click();
  await expect(page.getByRole("radio", { name: /^Sobol/ })).toBeChecked();
  await expect(page.getByText("Every row fits a Sobol design: 100 base points, 3 inputs, 5 rows per base point.")).toBeVisible();
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  await studio.closePopover();

  // The methods that start off take the same rows.
  await studio.openBox();

  for (const name of ["HDMR", "Rank", "HSIC"]) await studio.chip(name).click();
  await studio.done();
  expect(await studio.methods()).toHaveLength(9);
  const { sheets } = await readXlsx(new Uint8Array((await studio.export("Excel")).bytes));
  const about = sheets.find((sheet) => sheet.name === "About")?.rows.map((row) => row.join(" ")).join("\n") ?? "";

  for (const key of ["hdmr", "rank", "hsic"]) expect(about).toMatch(new RegExp(`^${key} .*rows: 200`, "m"));

  await studio.sampling.click();
  await page.getByRole("radio", { name: /^Random sample/ }).check();
  await studio.closePopover();
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: random sample");
  expect(await studio.methods()).toHaveLength(8);
  expect(await studio.methods()).not.toContain("Sobol");
});

test("rows: Sobol needs a result for every row of its design, and the other methods do not", async ({ studio, page }) => {
  await studio.open(file("failed.csv", toText(saltelli(100).map((r, i) => (i === 7 ? [...r.slice(0, 3), "failed"] : r)))));
  await expect(studio.alerts).toContainText("Sobol needs every row. Without this row, only methods that accept any random sample can be used.");
  await studio.button("Leave it out").click();
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: Sobol design, 100 base points");
  expect(await studio.methods()).toHaveLength(5);
  await studio.openBox();
  await expect(studio.reasons).toContainText("Sobol: a result for every run is required.");
  await expect(page.getByRole("figure", { name: /against/ })).toBeVisible();
});

test("rows: a table that the user calls a Sobol design is checked, and refused with the rows that do not fit", async ({ studio, page }) => {
  await studio.open(file("changed.csv", toText(damaged(100))));
  await expect(studio.sampling).toHaveText("Rows: design made elsewhere");
  const reason = page.getByText(/Rows 14 and 16 have different values of b\. In a complete Sobol design they are equal\./);
  await expect(reason).toBeVisible();
  await studio.sampling.click();
  await page.getByRole("radio", { name: /^Sobol/ }).check();
  await expect(studio.sampling).toHaveText("Rows: not a complete Sobol design");
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  await studio.closePopover();
  await expect(page.getByRole("heading", { name: "These rows are not a complete Sobol design" })).toBeVisible();
  await expect(reason).toBeVisible();
  await expect(studio.grid).toHaveCount(0);

  // The corrected copy keeps the choice, and now it fits.
  await studio.open(file("corrected.csv", toText(saltelli(100))));
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: Sobol design, 100 base points");
  expect(await studio.methods()).toContain("Sobol");
});

/** An eFAST design of SALib with 3 inputs and 257 points per curve, and its indices from Python. */
const EFAST = efastGolden.find((t) => t.name === "SALib, 3 inputs, M = 4")!;

const efastGrid = (table = EFAST): Grid => [["x1", "x2", "x3", "y"], ...table.x.map((x, i) => [...x, table.y[i]])];

for (const engine of ["JAX", "Rust"] as const) {
  test(`rows: an eFAST design of SALib is recognised, and gives the indices of Python with ${engine}`, async ({ studio, page }) => {
    await page.getByRole("radio", { name: engine }).click();
    await studio.open(file("fast.csv", toText(efastGrid())));
    await studio.done();
    await expect(studio.sampling).toHaveText("Rows: eFAST design, 257 points per curve");
    expect(await studio.methods()).toEqual(["eFAST"]);
    const rows = await studio.results();
    expectClose(values(rows, "efast", "S1"), EFAST.S1, 1e-9, "S1");
    expectClose(values(rows, "efast", "ST"), EFAST.ST, 1e-9, "ST");
    await studio.about();
    await expect(page.getByText("eFAST uses all 771 rows.")).toBeVisible();
    await studio.openBox();
    await expect(studio.reasons).toContainText("the rows of an eFAST design follow paths, so they are not a random sample");

    for (const name of ["PCE", "HDMR", "Rank", "HSIC"]) await expect(studio.chip(name)).toHaveAttribute("aria-disabled", "true");
    await studio.sampling.click();
    await expect(page.getByText("Every row fits an eFAST design: 257 points per curve, 3 inputs.")).toBeVisible();
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
    studio.expectClean();
  });
}

test("rows: a table that the user calls an eFAST design is checked, and every row needs a result", async ({ studio, page }) => {
  const change = (row: number, column: number, value: number | string): Grid => efastGrid().map((r, i) => (i === row ? r.map((v, j) => (j === column ? value : v)) : r));

  await studio.open(file("changed.csv", toText(change(300, 1, 299))));
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: random sample");
  await studio.sampling.click();
  await page.getByRole("radio", { name: /^eFAST/ }).check();
  await expect(studio.sampling).toHaveText("Rows: not a complete eFAST design");
  await studio.closePopover();
  await expect(page.getByRole("heading", { name: "These rows are not a complete eFAST design" })).toBeVisible();
  await expect(page.getByText("The value of x2 in row 301 does not fit. In an eFAST design, the values of each input go up and down evenly.")).toBeVisible();
  await expect(studio.grid).toHaveCount(0);

  await studio.open(file("failed.csv", toText(change(300, 3, "failed"))));
  await expect(studio.alerts).toContainText("eFAST needs every row, and no other method can use the rows of this design. So correct your file and open it again.");
  await expect(studio.button("Leave it out")).toHaveCount(0);

  await studio.open(file("corrected.csv", toText(efastGrid())));
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: eFAST design, 257 points per curve");
});

test("rows: an eFAST design with normal inputs is recognised when their distribution is set", async ({ studio, page }) => {
  await studio.open(file("normal.csv", toText(efastGrid(efastGolden.find((t) => t.normal !== null)))));
  await studio.done();
  await studio.sampling.click();
  await page.getByRole("radio", { name: /^eFAST/ }).check();
  await expect(page.getByText(/^Not a complete eFAST design\. In rows 2 to 258, the values of x1 .* If this input has a normal distribution, set it in the header of its column\.$/)).toBeVisible();
  await studio.closePopover();

  for (const name of ["x1", "x3"]) {
    await studio.column(name);
    await studio.choose(`Distribution of ${name}`, "Normal");
    await studio.closePopover();
  }

  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: eFAST design, 257 points per curve");
  expect(await studio.methods()).toEqual(["eFAST"]);
});

test("rows: a design that the studio cannot read is recognised, and the user can take it as a random sample", async ({ studio, page }) => {
  await studio.open(file("salib.csv", toText(damaged(100))));
  await expect(studio.sampling).toHaveText("Rows: design made elsewhere");
  await expect(page.getByRole("heading", { name: "These rows look like a design for one method" })).toBeVisible();
  await expect(page.getByText(/Only one input changes in \d+ of 500 rows/)).toBeVisible();
  await expect(studio.grid).toHaveCount(0);
  await studio.openBox();
  await expect(studio.reasons).toContainText("the rows of a design for one method are not a random sample");
  await expect(studio.reasons).toContainText("the studio does not know the order of a design made elsewhere");
  await expect(studio.chip("PCE")).toHaveAttribute("aria-disabled", "true");
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);

  await studio.button("Take the rows as a random sample").click();
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: random sample");
  expect(await studio.methods()).toHaveLength(5);

  // The way back, with the keyboard.
  await studio.sampling.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("radio", { name: /^Random sample/ })).toBeChecked();
  expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  await page.getByRole("radio", { name: /^Another design for one method/ }).check();
  await studio.closePopover();
  await expect(studio.grid).toHaveCount(0);
  await studio.button("Generate a design here").click();
  await expect(page.getByRole("dialog", { name: "Generate a sampling design" })).toBeVisible();
});

test("rows: an ordinary table counts as a random sample, and the user can say that it is a design", async ({ studio, page }) => {
  await studio.open(file("lab.csv", toText(labTable())));
  await studio.done();
  await expect(studio.sampling).toHaveText("Rows: random sample");
  await studio.sampling.click();
  await page.getByRole("radio", { name: /^Another design for one method/ }).check();
  await studio.closePopover();
  await expect(page.getByRole("heading", { name: "These rows are a design for one method" })).toBeVisible();

  // A corrected copy of the same table keeps what the user said. Another table starts again.
  await studio.open(file("lab2.csv", toText(labTable(200))));
  await expect(studio.sampling).toHaveText("Rows: design made elsewhere");
  await studio.example();
  await expect(studio.sampling).toHaveText("Rows: random sample");
});

for (const scheme of ["light", "dark"] as const) {
  for (const width of [390, 768, 1280, 1440]) {
    test(`methods: the new parts pass the accessibility checks in ${scheme} mode at ${width} px`, async ({ studio, page }) => {
      const check = async (state: string) => {
        // Something that fades in has a lower contrast for a moment. A turning symbol never ends.
        await page.evaluate(() => Promise.all(document.getAnimations().flatMap((a) => (a.effect?.getComputedTiming().endTime === Infinity ? [] : [a.finished]))));
        const { violations } = await new AxeBuilder({ page }).analyze();
        expect.soft(violations.map((v) => `${v.id}: ${v.nodes[0].html.slice(0, 200)} ${v.nodes[0].failureSummary}`), state).toEqual([]);
      };

      await page.emulateMedia({ colorScheme: scheme });
      await page.setViewportSize({ width, height: 900 });
      await studio.restart();
      await studio.done();
      await studio.openBox();
      await studio.chip("PAWN").click();
      await check("the open box");
      expect(await studio.box.evaluate((e) => e.scrollWidth - e.clientWidth), "nothing runs out of the box").toBeLessThanOrEqual(0);

      await studio.open(file("salib.csv", toText(damaged(40))));
      await expect(page.getByRole("heading", { name: "These rows look like a design for one method" })).toBeVisible();
      await check("a design made elsewhere");
      await studio.sampling.click();
      await expect(page.getByRole("radio", { name: /^Another design for one method/ })).toBeChecked();
      // While the popover fades in, its text is too light.
      await expect(page.locator("[data-slot=popover-content]")).toHaveCSS("opacity", "1");
      await check("how the rows were sampled");
      await studio.closePopover();

      await studio.button("Generate a design here").click();
      await page.getByRole("radio", { name: /^Random sample/ }).check();
      await check("the form for a random sample");
    });
  }
}
