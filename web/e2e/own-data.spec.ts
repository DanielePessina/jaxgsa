/** "I already have data": one table with inputs and results. */

import { readFile } from "node:fs/promises";
import { readXlsx, writeXlsx } from "hucre/xlsx";
import { expect, expectClose, file, inputsOf, labTable, LAB_INPUTS, seededRandom, test, toText, values, type Grid, type ResultRow, type UploadFile } from "./helpers";

declare global {
  interface Window {
    openWorkers: string[];
    releaseSlow: () => void;
  }
}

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
    await studio.open(make());
    await expect(studio.counts).toHaveText("300 rows, 4 inputs, 1 output");
    const rows = await studio.results();
    expect(inputsOf(rows)).toEqual(LAB_INPUTS);
    expect(new Set(rows.map((r) => r.method))).toEqual(new Set(["pce", "shapley", "borgonovo", "pawn", "optimal_transport"]));

    // Every version of the file holds the same numbers.
    expectClose(values(rows, "pce", "ST"), REFERENCE_ST, 1e-9, "PCE ST");
    studio.expectClean();
  });
}

/** From the comma-separated version. The point is that all versions agree. */
const REFERENCE_ST = [0.5412651613160521, 0.15620798588410648, 0.3135641740113275, 0.0020278559029636503];

/** Python (jaxgsa, float64, order 3) on the clean rows, with ranges from those rows. */
const DROPPED_ROWS = {
  "sd.csv": {
    "Yield (%)": {
      S1: [0.523943134311982, 0.1443520767952454, 0.3207344396808326, 0.0017020615116490807],
      ST: [0.5325571427875861, 0.14953965929174265, 0.3286985929430325, 0.001730650056564447],
      Sh: [0.5277086127665364, 0.14640302888882323, 0.32417355919423835, 0.0017147991504020965],
      PAWN: [0.3667898193760263, 0.21434902644580064, 0.28177865612648223, 0.17],
    },
    "Purity (%)": {
      S1: [0.9163035115330643, 0.012918820464796062, 0.02870990359861912, 0.04123723585778834],
      ST: [0.9170757578019786, 0.013383445830705264, 0.02942364679500184, 0.04123978509265173],
      Sh: [0.9166410791316092, 0.013102458953767021, 0.029018091335621426, 0.04123837057900237],
      PAWN: [0.5588095238095239, 0.188003663003663, 0.19815004262574593, 0.15442528735632183],
    },
  },
  "runaway.csv": {
    "Yield (%)": {
      S1: [0.5239436574879327, 0.14435947333837337, 0.3207267984808973, 0.0017044998904383452],
      ST: [0.5325557574841732, 0.14954668477178365, 0.328689313438823, 0.0017329266087131796],
      Sh: [0.5277079443800424, 0.14641001665848002, 0.324164873279357, 0.001717165682120787],
      PAWN: [0.36490683229813664, 0.22669085712563974, 0.2821019560149995, 0.16080036904624612],
    },
    "Purity (%)": {
      S1: [0.9163046602070793, 0.012918946802650865, 0.02870814958915774, 0.04123797652925696],
      ST: [0.9170767153891516, 0.013383522854017648, 0.029421726643484955, 0.041240512227484996],
      Sh: [0.9166421140602273, 0.013102543624632569, 0.029016237061623245, 0.04123910525351687],
      PAWN: [0.5590659340659341, 0.18669374104156714, 0.1967342120794806, 0.15458136316457155],
    },
  },
} as const;

test("own data: left-out rows no longer set the input ranges", async ({ studio }) => {
  for (const [name, golden] of Object.entries(DROPPED_ROWS)) {
    const text = await readFile(`e2e/fixtures/${name}`, "utf8");
    const lines = text.trimEnd().split(/\r?\n/);
    const clean = lines.filter((line, i) => i === 0 || (name === "sd.csv" ? !/^(?:Average|SD),/.test(line) : !line.includes(",failed,")));
    expect(clean.length).toBe(lines.length - (name === "sd.csv" ? 2 : 1));

    await studio.open(file(name, text));
    await studio.button(name === "sd.csv" ? "Leave them out" : "Leave it out").click();
    await studio.done();

    if (name === "sd.csv") {
      await expect(studio.header("pH")).toContainText("6.03 to 8");

      const { bytes } = await studio.export("Excel");
      const about = (await readXlsx(new Uint8Array(bytes))).sheets.find((s) => s.name === "About");
      const range = about?.rows.find((r) => r[0] === "pH" && r[1] === "uniform");
      expect(Number(range?.[2])).toBeCloseTo(6.033, 9);
      expect(Number(range?.[3])).toBeCloseTo(7.995, 9);
    }

    const leftOut = await studio.results();

    await studio.open(file(`clean-${name}`, `${clean.join("\n")}\n`));
    const withoutRows = await studio.results();

    const pick = (rows: ResultRow[]) =>
      rows.flatMap((r) =>
        r.method === "pce" || r.method === "shapley" || r.method === "pawn"
          ? [[r.method, r.output, r.input, r.index, r.value] as const]
          : [],
      );

    const [got, want] = [pick(leftOut), pick(withoutRows)];
    expect(got.map((r) => r.slice(0, 4))).toEqual(want.map((r) => r.slice(0, 4)));
    got.forEach((r, i) => expect(Math.abs(r[4] - want[i][4]), `${name} ${r.slice(0, 4).join(" ")}`).toBeLessThan(1e-9));

    for (const [output, indexes] of Object.entries(golden)) {
      expectClose(values(leftOut, "pce", "S1", output), [...indexes.S1], 1e-9, `${name} ${output} PCE S1`);
      expectClose(values(leftOut, "pce", "ST", output), [...indexes.ST], 1e-9, `${name} ${output} PCE ST`);
      expectClose(values(leftOut, "shapley", "Sh", output), [...indexes.Sh], 1e-9, `${name} ${output} Shapley Sh`);
      expectClose(values(leftOut, "pawn", "PAWN", output), [...indexes.PAWN], 1e-9, `${name} ${output} PAWN`);
    }

    studio.expectClean();
  }
});

test("own data: ranges can be set only after rows are left out, and a row counter stays ignored", async ({ studio, page }) => {
  await studio.open("e2e/fixtures/sd.csv");
  await studio.button("Settings of pH").click();
  await expect(page.getByText("Use this column as")).toBeVisible();
  await expect(page.getByLabel("Highest value")).toHaveCount(0);
  await page.keyboard.press("Escape");
  await studio.button("Leave them out").click();
  await studio.button("Settings of pH").click();
  await expect(page.getByLabel("Highest value")).toHaveValue("7.995");
  await page.keyboard.press("Escape");

  const rows = Array.from({ length: 30 }, (_, i) => [i + 1, 60 + i, i === 12 ? "failed" : i % 5]);
  await studio.open(file("counter.csv", toText([["", "T", "Yield"], ...rows])));
  await studio.button("Leave it out").click();
  await expect(studio.counts).toContainText("1 input, 1 output");

  await studio.open(file("constant.csv", toText([["T", "pH", "Yield"], ...rows.map((r, i) => [r[1], 7, i % 5]), ["Max", 9, 2]])));
  await studio.button("Leave it out").click();
  await expect(studio.alerts).toContainText('"pH" has the same value in every row');
});

test("own data: an Excel workbook with several sheets and title rows", async ({ studio, page }) => {
  await studio.open("e2e/fixtures/campaign.xlsx");
  await expect(studio.counts).toContainText("4 inputs, 2 outputs");
  await studio.button("Reading options").click();
  await expect(page.getByRole("combobox", { name: "Sheet", exact: true })).toBeVisible();
  await studio.closePopover();
  await studio.done();
  await studio.choose("Output", "Purity (%)");

  for (const m of ["Shapley", "Borgonovo", "PAWN", "PCE"]) {
    await studio.method(m);
    await expect(page.getByRole("tabpanel").getByRole("table")).toContainText("Temperature");
    await expect(page.locator(".recharts-bar-rectangle").first()).toBeVisible();
  }

  const { name, bytes } = await studio.export("Excel");
  expect(name).toBe("results.xlsx");
  expect(bytes.subarray(0, 2).toString()).toBe("PK");
  studio.expectClean();
});

test("own data: rows that cannot be used are left out only with consent", async ({ studio, page }) => {
  const broken = labTable();
  broken[5][2] = "";
  broken[9][7] = "n/a";
  broken[12][7] = "<LOD";
  await studio.open(file("lab.csv", toText(broken)));
  await expect(studio.alerts).toContainText("3 rows of 300 cannot be used as they are.");
  await expect(studio.grid).toHaveCount(0);

  // A problem leads to its row.
  await studio.button("Show them").click();
  await studio.button(/H10 .*n\/a/).click();
  await studio.closePopover();
  await expect(page.locator('[role="gridcell"][aria-selected="true"]')).toHaveText("10");

  await studio.button("Leave them out").click();
  await studio.done();
  await expect(page.getByText("About these results: 3 rows left out")).toBeVisible();
  await studio.about();
  await expect(page.getByText("3 rows left out. The Excel file lists them.")).toBeVisible();
  await expect(page.getByText("Dots: 297 rows.")).toBeVisible();

  // Another use of a column can change which rows are bad, so the consent is gone.
  await studio.column("Catalyst (g/L)");
  await studio.choose("Use of Catalyst (g/L)", "Ignored");
  await expect(studio.alerts).toContainText("3 rows of 300");
});

test("own data: ranges are a guess until the user sets them, and they change the result", async ({ studio, page }) => {
  await studio.open(file("lab.csv", toText(lab)));
  const before = values(await studio.results(), "pce", "S1");
  await studio.method("PCE");
  await expect(page.getByText(/The input ranges are a guess from your table/)).toBeVisible();

  await studio.column("Temperature (°C)");
  const low = page.getByLabel("Lowest value");
  await low.fill("70");
  await expect(page.getByText("Set by you.")).toBeVisible();
  await studio.closePopover();
  await expect(page.getByText(/3 input ranges are a guess/)).toBeVisible();
  expect(values(await studio.results(), "pce", "S1")[0]).not.toBeCloseTo(before[0], 3);
  await studio.button(/note/).click();
  await expect(page.getByText(/have a value of Temperature \(°C\) outside the range/)).toBeVisible();
  await studio.closePopover();

  // A range that makes no sense stops the calculation.
  await studio.column("Temperature (°C)");
  await low.fill("95");
  await expect(studio.alerts.first()).toContainText("the lowest value must be below the highest");
  await expect(studio.grid).toHaveCount(0);
});

test("own data: a corrected copy of the file keeps the ranges, and can be dropped anywhere", async ({ studio, page }) => {
  await studio.open(file("lab.csv", toText(lab)));
  await studio.column("Temperature (°C)");
  await page.getByLabel("Lowest value").fill("50");
  await studio.closePopover();
  await page.evaluate((text) => {
    const data = new DataTransfer();
    data.items.add(new File([text], "lab-fixed.csv"));
    document.querySelector("main")?.dispatchEvent(new DragEvent("drop", { dataTransfer: data, bubbles: true, cancelable: true }));
  }, toText(lab));
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("lab-fixed.csv");
  await expect(studio.header("Temperature (°C)")).toContainText("50 to");
});

test("own data: a second file opened while the first is still being read wins, and stops the first", async ({ studio, page }) => {
  await page.evaluate(() => {
    const real = File.prototype.arrayBuffer;
    const opened: string[] = [];
    window.openWorkers = opened;
    window.releaseSlow = () => {};

    File.prototype.arrayBuffer = function () {
      if (this.name !== "slow.csv") return real.call(this);

      return new Promise<ArrayBuffer>((resolve, reject) => {
        window.releaseSlow = () => {
          void real.call(this).then(resolve, reject);
        };
      });
    };

    const Real = window.Worker;
    window.Worker = class extends Real {
      constructor(url: string | URL, options?: WorkerOptions) {
        super(url, options);

        if (/open\.worker/.test(String(url))) opened.push(String(url));
      }
    };
  });

  const rows = Array.from({ length: 120 }, (_, i) => `${i % 10},${i % 7},${i / 10}`);

  const text = (name: string) => `a,b,${name}\n${rows.join("\n")}\n`;
  await page.getByLabel("Table file").setInputFiles([file("slow.csv", text("first"))]);
  await page.getByLabel("Table file").setInputFiles([file("second.csv", text("second"))]);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("second.csv");
  await page.evaluate(() => window.releaseSlow());
  await page.waitForTimeout(300);

  await expect(page.getByRole("heading", { level: 1 })).toHaveText("second.csv");
  await expect(studio.alerts).toHaveCount(0);
  expect(await page.evaluate(() => window.openWorkers)).toHaveLength(1);
});

test("own data: roles can be changed, and a bad choice is explained", async ({ studio }) => {
  await studio.open(file("small.csv", toText(lab.map((r) => [r[1], r[2], r[7]]))));
  await studio.column("Yield (%)");
  await studio.choose("Use of Yield (%)", "Ignored");
  await expect(studio.alerts).toContainText("Choose at least one output column.");
  await studio.column("Operator");
  await studio.choose("Use of Operator", "Output");
  await expect(studio.alerts).toContainText('"Operator" does not hold numbers.');
});

test("own data: several outputs over time", async ({ studio, page }) => {
  const rows = lab.slice(1).map((r) => [r[2], r[3], Number(r[7]), Number(r[7]) * 2, Number(r[3]) * 5]);
  await studio.open(file("t.csv", toText([["a", "b", "y_t10", "y_t2.5", "z"], ...rows])));
  await expect(studio.counts).toHaveText("300 rows, 2 inputs, 3 outputs");
  await studio.done();
  await studio.choose("Time", "10");
  await expect(page.getByRole("combobox", { name: "Time" })).toContainText("10");
  await expect(studio.header("y_t10").getByRole("button", { name: "Plot y_t10" })).toHaveAttribute("aria-pressed", "true");
  await studio.header("y_t2.5").getByRole("button", { name: "Plot y_t2.5" }).click();
  await expect(page.getByRole("combobox", { name: "Time" })).toContainText("2.5");
  await studio.choose("Output", "z");
  await expect(page.getByRole("combobox", { name: "Time" })).toHaveCount(0);
  await expect(studio.grid.getByRole("row").nth(1).getByRole("button", { name: "Plot b" })).toBeVisible();
});

test("own data: a pasted table", async ({ studio, page }) => {
  await page.evaluate((text) => {
    const data = new DataTransfer();
    data.setData("text/plain", text);
    document.body.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, toText(lab, "\t"));
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Pasted table");
  await expect(studio.counts).toHaveText("300 rows, 4 inputs, 1 output");
});

for (const [name, upload, message] of [
  ["old Excel format", file("a.xls", "x"), /save it as \.xlsx/],
  ["pickle", file("a.pkl", "x"), /can run code/],
  ["empty file", file("a.csv", ""), /empty/],
  ["broken workbook", file("a.xlsx", "PK\u0003\u0004 not a zip"), /./],
] as const) {
  test(`own data: ${name} is refused with a reason`, async ({ studio, page }) => {
    await page.getByLabel("Table file").setInputFiles(upload);
    await expect(studio.alerts).toContainText(message);

    // The next good file clears it.
    await studio.open(file("lab.csv", toText(lab)));
    await expect(studio.alerts).toHaveCount(0);
  });
}

test("own data: order 0 cannot run", async ({ studio, page }) => {
  await studio.open(file("lab.csv", toText(lab)));
  await studio.button(/^Settings$/).click();
  await page.getByLabel("Polynomial order").fill("0");
  await expect(studio.alerts.first()).toContainText(/must be a whole number of 1 or more/);
  await expect(studio.grid).toHaveCount(0);
});

interface Golden {
  x: number[][];
  y: number[];
  expected: Record<string, number[]>;
  tolerance: { rtol: number; atol: number };
  config: { order?: number };
}

const GOLDENS: [string, Record<string, string>][] = [
  ["pce", { S1: "S1", ST: "ST" }],
  ["shapley", { Sh: "Sh" }],
  ["borgonovo", { delta: "delta", S1: "S1" }],
  ["pawn", { PAWN: "pawn" }],
];

for (const [method, labels] of GOLDENS) {
  test(`own data: ${method} gives the same numbers as the Python package`, async ({ studio, page }) => {
    // SAFETY: the golden files are part of this repository and have this shape.
    const golden = JSON.parse(await readFile(`../goldens/v1.1.0/${method}.json`, "utf8")) as Golden;
    await studio.open(file("golden.csv", toText([["x1", "x2", "x3", "y"], ...golden.x.map((r, i) => [...r, golden.y[i]])])));
    // The reference rows are a whole Saltelli table, and Python takes them as a random sample.
    await studio.button("Take the rows as a random sample").click();

    for (const name of ["x1", "x2", "x3"]) {
      await studio.column(name);
      await page.getByLabel("Lowest value").fill(String(-Math.PI));
      await page.getByLabel("Highest value").fill(String(Math.PI));
      await studio.closePopover();
    }

    if (golden.config.order) {
      await studio.button(/^Settings$/).click();
      await page.getByLabel("Polynomial order").fill(String(golden.config.order));
      await studio.closePopover();
    }

    const rows = await studio.results();

    for (const [index, key] of Object.entries(labels)) {
      const { rtol, atol } = golden.tolerance;
      const want = golden.expected[key];
      values(rows, method, index).forEach((got, i) =>
        expect(Math.abs(got - want[i]), `${index}[${i}]: ${got} against ${want[i]}`).toBeLessThanOrEqual(atol + rtol * Math.abs(want[i])),
      );
    }
  });
}

test("own data: summary rows and columns that are easy to misread are pointed out", async ({ studio, page }) => {
  const rows = lab.slice(1, 60).map((r, i) => [i + 1, r[2], r[3], r[7]]);
  await studio.open(file("s.csv", toText([["Sample", "Flow", "EC50", "Pressure"], ...rows, ["Average", 75, 1.5, 60]])));
  await expect(studio.alerts).toContainText('looks like a summary ("Average")');
  await studio.button(/note/).click();
  await expect(page.getByText(/only the last number column, "Pressure", is used as an output/)).toBeVisible();
});

test("own data: methods that do not fit are left out, each with its reason", async ({ studio, page }) => {
  const linked = lab.slice(1).map((r) => [r[2], Number(r[2]) * 2 + Number(r[3]), r[7]]);
  await studio.open(file("linked.csv", toText([["a", "b", "y"], ...linked])));
  await studio.done();
  expect(await studio.methods()).toEqual(["Borgonovo", "PAWN", "Optimal transport"]);
  await studio.openBox();
  await expect(studio.reasons).toContainText("PCE, Shapley and VKOGA: independent inputs are required, but a and b move together");

  await studio.open(file("short.csv", toText(lab.slice(0, 41).map((r) => [r[2], r[3], r[7]]))));
  await studio.done();
  expect(await studio.methods()).toEqual(["PCE", "Shapley"]);
  await expect(studio.reasons).toContainText("Borgonovo, PAWN and Optimal transport: comparing distributions takes at least 100 rows. There are 40");

  // An output with a few levels: delta has no meaning for it.
  await studio.open(file("levels.csv", toText([["a", "b", "score"], ...lab.slice(1).map((r) => [r[2], r[3], Math.round(Number(r[7]) / 20)])])));
  await studio.done();
  await studio.method("Borgonovo");
  await expect(page.getByRole("tabpanel")).toContainText("only a few different values");
});

test("own data: the grid ranks every input in every method, and sorts by the one chosen", async ({ studio, page }) => {
  await studio.open(file("lab.csv", toText(lab)));
  await studio.done();
  const first = studio.grid.getByRole("row").nth(1);
  await expect(studio.grid.getByRole("row")).toHaveCount(5);
  await expect(first).toContainText("Temperature");
  await expect(first.getByRole("meter", { name: "Temperature (°C), PCE ST" })).toHaveAttribute("aria-valuetext", /^0\.5413, rank 1/);
  await studio.button(/^Sort by PAWN/).click();
  await expect(studio.grid.locator('th[aria-sort="descending"]')).toContainText("PAWN");
  await expect(first.getByRole("meter", { name: /PAWN/ })).toHaveAttribute("aria-valuetext", /rank 1(?:,|$)/);

  // The choice of an input is one choice for the table, the grid and the plot.
  await page.getByRole("region", { name: "Table", exact: true }).getByRole("button", { name: "Plot Catalyst (g/L)" }).click();
  await expect(studio.grid.getByRole("button", { name: "Plot Catalyst (g/L)" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("figure", { name: "Yield (%) against Catalyst (g/L)" })).toBeVisible();
});

test("own data: the image of a long grid holds every input", async ({ studio, page }) => {
  await page.setViewportSize({ width: 1440, height: 700 });
  const random = seededRandom(5);
  const names = Array.from({ length: 30 }, (_, i) => `in${i + 1}`);

  const rows = Array.from({ length: 200 }, () => names.map(() => Number(random().toFixed(4))));

  await studio.open(file("long.csv", toText([[...names, "y"], ...rows.map((r) => [...r, r[0] + 2 * r[1]])])));
  await studio.done();
  expect(await studio.grid.evaluate((e) => e.scrollHeight > e.clientHeight), "the grid scrolls on the page").toBe(true);
  const { height } = (await studio.grid.locator("table").boundingBox()) ?? { height: Infinity };
  const { bytes } = await studio.export("image");
  // The height stands in the header of a PNG. The picture has three dots per pixel of the page.
  expect(bytes.readUInt32BE(20) / 3).toBeGreaterThan(height);
  expect(await studio.grid.evaluate((e) => e.scrollHeight > e.clientHeight), "the page is as before").toBe(true);
});

test("own data: a space-separated table names the cause", async ({ studio, page }) => {
  await page.getByLabel("Table file").setInputFiles(file("space.txt", "x1 x2 y\n1 2 3\n4 5 7\n2 6 9\n"));
  await expect(studio.alerts).toContainText("columns separated by spaces");
  await expect(page.getByRole("heading", { level: 1 })).not.toHaveText("space.txt");

  await page.getByLabel("Table file").setInputFiles(file("r.txt", '"T" "c" "Yield"\n"1" 87 2.416 43.182\n"2" 68 1.064 17.377\n'));
  await expect(studio.alerts).toContainText("columns separated by spaces");
  await expect(page.getByRole("heading", { level: 1 })).not.toHaveText("r.txt");
});

test("own data: a percent column that sounds like a result is not replaced by another output", async ({ studio, page }) => {
  await studio.open(file("percent.csv", toText([
    ["T", "c", "Yield"],
    [87, 2.42, "43.2%"],
    [68, 1.06, "17.4%"],
    [73, 0.81, "20.8%"],
  ])));
  await expect(studio.alerts).toContainText("Choose at least one output column.");
  await expect(studio.grid).toHaveCount(0);
  await studio.button(/note/).click();
  await expect(page.getByText('"Yield" is ignored, because its cells are not plain numbers, such as "43.2%". To use the column, write plain numbers in your file.')).toBeVisible();
});

test("own data: an Excel table with grouped text does not name Reading options", async ({ studio }) => {
  const bytes = await writeXlsx({
    sheets: [{
      name: "Sheet1",
      rows: [["P", "Q", "Yield"], ["662", "1.451", 4], ["859", "8.352", 5], ["1.048", "1.195", 6]],
    }],
  });

  await studio.open(file("mixed.xlsx", Buffer.from(bytes)));
  await expect(studio.alerts).toContainText("Ignore the column to continue.");
  await expect(studio.alerts).not.toContainText("Reading options");
});

test("own data: two columns without a name at the end stop the page", async ({ studio, page }) => {
  await page.getByLabel("Table file").setInputFiles(file("dkomma.csv", "T,c,Ausbeute\n87,2,42,43,18\n68,1,06,17,38\n73,0,81,20,76\n"));
  await expect(studio.alerts).toContainText("The last two columns have no name");
  await expect(studio.grid).toHaveCount(0);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("dkomma.csv");
});

test("own data: an output near 1e-200 says that its variance is too small", async ({ studio, page }) => {
  const rows = Array.from({ length: 60 }, (_, i) => {
    const a = (i % 10) / 10;
    const b = (i % 7) / 7;

    return [a, b, (a + 2 * b + a * b) * 1e-200];
  });

  await studio.open(file("tiny.csv", toText([["a", "b", "y"], ...rows])));
  await studio.done();
  await studio.method("PCE");
  await expect(page.getByRole("alert")).toContainText("variance of y is too small to compute");
  await studio.method("Shapley");
  await expect(page.getByRole("alert")).toContainText("variance of y is too small to compute");
});
