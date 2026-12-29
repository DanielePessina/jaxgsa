import { deflateRawSync } from "node:zlib";
import { beforeAll, describe, expect, it } from "vitest";
import { writeXlsx } from "hucre/xlsx";
import { analyzeCloud, analyzeGenerated, generateDesign } from "@/site/engine";
import { initJax, jaxKernels } from "@/site/jaxKernels";
import { type GeneratedDesign } from "@/site/model";
import type { ProblemSpec } from "@/jaxgsa/sampling";
import { address, columnLetter, isNote, type Cell, type RawTable } from "./cells";
import { csvCell, resultsTable, resultsWorkbook, runTable, runWorkbook, toCsv, toWorkbook, type DesignRecipe } from "./exportTable";
import { guessRoles, interpretSheet, matchName, readNumber, roundOutward, type Role } from "./interpret";
import { openTable, refuseFile } from "./openTable";
import { rowsFromPaste } from "@/studio/pasteInputs";
import { findRecipe } from "@/studio/recipe";
import { detectDelimiter, readText } from "./readText";
import { countOutside, findColumnProblems, findLinkedInputs, findMissingColumns, findRowProblems, looksLikeDesignCsv, matchRuns, readData, readRunOutputs } from "./study";
import { checkZip } from "./zipGuard";


const rolesOf = (t: RawTable, known?: { inputs: string[] }) => {
  const sheet = t.sheets[0];
  const table = interpretSheet(sheet);
  const guess = guessRoles(sheet, table, known);
  const roles = new Map([...guess].map(([k, v]): [number, Role] => [k, v.role]));
  const names = (role: Role) => table.columns.filter((c) => roles.get(c.index) === role).map((c) => c.name);

  return { sheet, table, roles, guess, inputs: names("input"), outputs: names("output"), ignored: names("ignore") };
};

/** A zip with one deflated entry. `declared` is the size the zip claims. */
function zip(name: string, body: Uint8Array, declared = body.length): Uint8Array<ArrayBuffer> {
  const packed = deflateRawSync(body);
  const n = Buffer.from(name);
  const local = Buffer.alloc(30);
  local.writeUInt32LE(0x04034b50, 0);
  local.writeUInt16LE(8, 8);
  local.writeUInt32LE(packed.length, 18);
  local.writeUInt32LE(declared, 22);
  local.writeUInt16LE(n.length, 26);
  const entry = Buffer.alloc(46);
  entry.writeUInt32LE(0x02014b50, 0);
  entry.writeUInt16LE(8, 10);
  entry.writeUInt32LE(packed.length, 20);
  entry.writeUInt32LE(declared, 24);
  entry.writeUInt16LE(n.length, 28);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(1, 10);
  end.writeUInt32LE(46 + n.length, 12);
  end.writeUInt32LE(30 + n.length + packed.length, 16);

  return new Uint8Array(Buffer.concat([local, n, packed, entry, n, end]));
}

const LAB = [
  "Sample ID,Date,Operator,Temperature (°C),Catalyst (g/L),Volume,Yield (%),Purity (%),Notes",
  "E1,2026-01-01,Ana,61.5,0.7,2,40.1,97,",
  "E2,2026-01-02,Ben,75.25,1.9,2,63.0,96,ok",
  "E3,2026-01-03,Ana,88,2.4,2,81.7,95,",
].join("\n");

describe("cells", () => {
  it("names columns like a spreadsheet", () => {
    expect([0, 25, 26, 701, 702].map(columnLetter)).toEqual(["A", "Z", "AA", "ZZ", "AAA"]);
    expect(address(11, 2)).toBe("C12");
  });
});

describe("text tables", () => {
  it("guesses roles for a lab export with extra columns", () => {
    const r = rolesOf(readText(LAB, "lab.csv"));
    expect(r.inputs).toEqual(["Temperature (°C)", "Catalyst (g/L)"]);
    expect(r.outputs).toEqual(["Yield (%)", "Purity (%)"]);
    expect(r.guess.get(5)?.reason).toBe("the same value in every row");
    expect(r.ignored).toEqual(["Sample ID", "Date", "Operator", "Volume", "Notes"]);
  });

  it("reads semicolons with decimal commas", () => {
    const r = rolesOf(readText("a;b;y\n1,5;2;3,25\n-0,5;4;1e3\n", "x.csv"));
    expect(r.table.decimalMark).toBe("comma");
    expect([...readData(r.sheet, r.table, r.roles).x]).toEqual([1.5, 2, -0.5, 4]);
    expect([...readData(r.sheet, r.table, r.roles).outputs[0].values]).toEqual([3.25, 1000]);
  });

  it("does not guess the meaning of 1,234", () => {
    const t = readText("a\ty\n1,234\t1\n2,500\t2\n3,125\t5\n", "x.tsv");
    const table = interpretSheet(t.sheets[0]);
    expect(table.decimalUnclear).toBe(true);
    expect(table.columns[0].bad[0]).toMatchObject({ address: "A2" });
    expect(table.columns[0].bad[0].problem).toContain("decimals or thousands");
    expect(interpretSheet(t.sheets[0], { decimalMark: "comma" }).columns[0].min).toBe(1.234);
  });

  it("asks when one column mixes short whole numbers with 1.234, and names the column", () => {
    const t = readText("a;y\n987;1\n1.234;2\n1.500;3\n", "x.csv");
    const table = interpretSheet(t.sheets[0]);
    const roles = new Map([...guessRoles(t.sheets[0], table)].map(([k, v]): [number, Role] => [k, v.role]));

    expect(table.decimalMark).toBe("point");
    expect(table.decimalUnclear).toBe(true);
    expect(table.columns[0].kind).toBe("number");
    expect(table.columns[0].decimalAmbiguous).toEqual({ whole: "987", point: "1.234" });
    expect(roles.get(0)).toBe("input");
    expect(findColumnProblems(table, roles)).toContain(
      '"a" mixes whole numbers such as "987" with numbers such as "1.234", so the point can mean decimals or thousands. Set Decimals under Reading options, or ignore the column.',
    );

    const answered = interpretSheet(t.sheets[0], { decimalMark: "point" });
    expect(answered.decimalUnclear).toBe(false);
    expect(answered.columns[0].decimalAmbiguous).toBeNull();
    expect(answered.columns[0].min).toBe(1.234);
    expect(findColumnProblems(answered, roles)).toEqual([]);
  });

  it("does not ask when another column settles the point, or for ordinary decimals", () => {
    const ordinary = readText("a;y\n987;1.5\n2;0.123\n3;4\n", "x.csv");
    const ot = interpretSheet(ordinary.sheets[0]);
    expect(ot.decimalMark).toBe("point");
    expect(ot.decimalUnclear).toBe(false);
    expect(ot.columns[0].decimalAmbiguous).toBeNull();

    const settled = readText("a;b\n987;1.5\n1.234;2.5\n3;4.5\n", "x.csv");
    expect(interpretSheet(settled.sheets[0]).decimalUnclear).toBe(false);
    expect(interpretSheet(settled.sheets[0]).columns[0].decimalAmbiguous).toBeNull();
  });

  it.each([
    ["tab", "a\tb\n1.234\t7.451\n2.345\t8.562\n"],
    ["semicolon", "a;b\n1.234;7.451\n2.345;8.562\n"],
    ["comma", "a,b\n1.234,7.451\n2.345,8.562\n"],
  ])("reads a column of 3 decimals in a %s file without a question", (_name, text) => {
    const r = rolesOf(readText(text, "x.csv"));
    expect(r.table.decimalMark).toBe("point");
    expect(r.table.decimalUnclear).toBe(false);
    expect(r.table.columns.every((c) => c.kind === "number" && c.decimalAmbiguous === null && c.bad.length === 0)).toBe(true);
    const data = readData(r.sheet, r.table, r.roles);
    expect([...data.x]).toEqual([1.234, 2.345]);
    expect([...data.outputs[0].values]).toEqual([7.451, 8.562]);
  });

  it("reads 3 decimals pasted from Excel without a question", () => {
    const rows = rowsFromPaste("Name\tLow\tHigh\nFlow\t1.234\t7.451\nPressure\t2.345\t8.562\n");
    expect(rows.map((r) => [r.name, r.low, r.high])).toEqual([
      ["Flow", "1.234", "7.451"],
      ["Pressure", "2.345", "8.562"],
    ]);
  });

  it("reads a 3-decimal column beside whole numbers in another column without a question", () => {
    const r = rolesOf(readText("a;b;y\n1.234;987;1\n7.451;5;2\n2.345;12;3\n", "x.csv"));
    expect(r.table.decimalUnclear).toBe(false);
    expect(r.table.columns.every((c) => c.decimalAmbiguous === null)).toBe(true);
    expect([...readData(r.sheet, r.table, r.roles).x]).toEqual([1.234, 987, 7.451, 5, 2.345, 12]);
  });

  it("reads decimal comma files without a question", () => {
    const r = rolesOf(readText("a;b;y\n1,5;2;3,25\n1,234;4;2,5\n", "x.csv"));
    expect(r.table.decimalMark).toBe("comma");
    expect(r.table.decimalUnclear).toBe(false);
    expect([...readData(r.sheet, r.table, r.roles).x]).toEqual([1.5, 2, 1.234, 4]);
  });

  it("reads 1.234 as a decimal in a comma file without a warning", () => {
    const t = readText("a,y\n987,1\n1.234,2\n", "x.csv");
    const table = interpretSheet(t.sheets[0]);
    expect(table.decimalMark).toBe("point");
    expect(table.decimalUnclear).toBe(false);
    expect(table.columns[0].bad).toEqual([]);
    expect(table.columns[0].min).toBe(1.234);
  });

  it("reads trailing commas in rows, in the header and in both", () => {
    const cases = [
      "x1,x2,y\n0.37,2.5,2.75,\n0.41,2.6,2.85,\n0.43,2.7,2.95,\n",
      "x1,x2,y,\n0.37,2.5,2.75\n0.41,2.6,2.85\n0.43,2.7,2.95\n",
      "x1,x2,y,\n0.37,2.5,2.75,\n0.41,2.6,2.85,\n0.43,2.7,2.95,\n",
    ];

    for (const text of cases) {
      const r = rolesOf(readText(text, "x.csv"));
      expect(r.table.columns.map((c) => c.name)).toEqual(["x1", "x2", "y"]);
      expect(r.inputs).toEqual(["x1", "x2"]);
      expect(r.outputs).toEqual(["y"]);
      expect(findColumnProblems(r.table, r.roles)).toEqual([]);
      expect([...readData(r.sheet, r.table, r.roles).x]).toEqual([0.37, 2.5, 0.41, 2.6, 0.43, 2.7]);
    }
  });

  it.each([
    ["comma", "temp,flow,yield\n85.98,1.17,60.3,ok\n84.2,1.2,61.1,ok\n"],
    ["tab", "temp\tflow\tyield\n85.98\t1.17\t60.3\tok\n84.2\t1.2\t61.1\tok\n"],
  ])("reads a %s table with an unnamed note column", (_name, text) => {
    const r = rolesOf(readText(text, "x.csv"));
    expect(r.table.columns.map((c) => c.name)).toEqual(["temp", "flow", "yield", "Column D"]);
    expect(r.inputs).toEqual(["temp", "flow"]);
    expect(r.outputs).toEqual(["yield"]);
    expect(r.ignored).toEqual(["Column D"]);
    const data = readData(r.sheet, r.table, r.roles);
    expect([...data.x]).toEqual([85.98, 1.17, 84.2, 1.2]);
    expect([...data.outputs[0].values]).toEqual([60.3, 61.1]);
  });

  it("reads a header with two names and rows of three numbers", () => {
    const r = rolesOf(readText("temp,flow\n85.98,1.17,60.3\n84.2,1.2,61.1\n", "x.csv"));
    expect(r.table.columns.map((c) => c.name)).toEqual(["temp", "flow", "Column C"]);
    expect(r.inputs).toEqual(["temp", "flow"]);
    expect(r.outputs).toEqual(["Column C"]);
    const data = readData(r.sheet, r.table, r.roles);
    expect([...data.x]).toEqual([85.98, 1.17, 84.2, 1.2]);
    expect([...data.outputs[0].values]).toEqual([60.3, 61.1]);
  });

  it("reads a tab CCD table with coded levels and whole-number responses without a question", () => {
    const r = rolesOf(readText("a\tb\ty\n-1\t-1\t10\n0\t0\t20\n1\t1\t30\n-1.682\t1.682\t40\n", "x.tsv"));
    expect(r.table.decimalUnclear).toBe(false);
    expect(r.table.columns.every((c) => c.decimalAmbiguous === null)).toBe(true);
    expect(r.inputs).toEqual(["a", "b"]);
    expect(r.outputs).toEqual(["y"]);
    expect([...readData(r.sheet, r.table, r.roles).x]).toEqual([-1, -1, 0, 0, 1, 1, -1.682, 1.682]);
  });

  it("reads a semicolon CCD table with +-1.414 without a question", () => {
    const r = rolesOf(readText("a;b;y\n-1;-1;10\n0;0;20\n1;1;30\n-1.414;1.414;40\n", "x.csv"));
    expect(r.table.decimalUnclear).toBe(false);
    expect(r.table.columns.every((c) => c.decimalAmbiguous === null)).toBe(true);
    expect(r.inputs).toEqual(["a", "b"]);
    expect(r.outputs).toEqual(["y"]);
  });

  it("reads a header longer than every row", () => {
    const r = rolesOf(readText("temp,flow,yield,comment\n85.98,1.17,60.3\n84.2,1.2,61.1\n", "x.csv"));
    expect(r.table.headerRow).toBe(0);
    expect(r.table.columns.map((c) => c.name)).toEqual(["temp", "flow", "yield", "comment"]);
    expect(r.inputs).toEqual(["temp", "flow"]);
    expect(r.outputs).toEqual(["yield"]);
    expect(r.ignored).toEqual(["comment"]);
    expect([...readData(r.sheet, r.table, r.roles).x]).toEqual([85.98, 1.17, 84.2, 1.2]);
  });

  it.each([
    ["title", "Experiment 5\n1,2,3\n4,5,6\n"],
    ["sep", "sep=;\n1;2;3\n4;5;6\n"],
    ["comment", "# comment\n1,2,3\n4,5,6\n"],
  ])("reads a %s line above rows of numbers", (_name, text) => {
    const r = rolesOf(readText(text, "x.csv"));
    expect(r.table.headerRow).toBeNull();
    expect(r.table.columns.map((c) => c.name)).toEqual(["Column A", "Column B", "Column C"]);
    expect(r.inputs).toEqual(["Column A", "Column B"]);
    expect(r.outputs).toEqual(["Column C"]);
    expect(findRowProblems(r.sheet, r.table, r.roles).map((p) => p.row)).toEqual([0]);
    const data = readData(r.sheet, r.table, r.roles, new Set([0]));
    expect([...data.x]).toEqual([1, 2, 4, 5]);
    expect([...data.outputs[0].values]).toEqual([3, 6]);
  });

  it("reads an Excel title above rows of numbers", async () => {
    const bytes = await writeXlsx({ sheets: [{ name: "Sheet1", rows: [["Study"], [1, 2, 3], [4, 5, 6]] }] });
    const t = await openTable(new Uint8Array(bytes).buffer, "title.xlsx");
    const r = rolesOf(t);
    expect(r.table.headerRow).toBeNull();
    expect(r.table.columns.map((c) => c.name)).toEqual(["Column A", "Column B", "Column C"]);
    expect(r.inputs).toEqual(["Column A", "Column B"]);
    expect(r.outputs).toEqual(["Column C"]);
    expect(findRowProblems(r.sheet, r.table, r.roles).map((p) => p.row)).toEqual([0]);
    const data = readData(r.sheet, r.table, r.roles, new Set([0]));
    expect([...data.x]).toEqual([1, 2, 4, 5]);
    expect([...data.outputs[0].values]).toEqual([3, 6]);
  });

  it("reads a header with one cell fewer as R write.table, with an unnamed first column", () => {
    const r = rolesOf(readText("x1,x2,y\n1,0.5,1.2,2.3\n2,0.3,2.4,3.1\n3,0.7,3.1,4.2\n", "r.csv"));
    expect(r.table.headerRow).toBe(0);
    expect(r.table.columns.map((c) => c.name)).toEqual(["Column A", "x1", "x2", "y"]);
    expect(r.inputs).toEqual(["x1", "x2"]);
    expect(r.outputs).toEqual(["y"]);
    expect(r.table.notes.join(" ")).toContain("R's write.table layout");
    expect(findColumnProblems(r.table, r.roles)).toEqual([]);
    const data = readData(r.sheet, r.table, r.roles);
    expect([...data.x]).toEqual([0.5, 1.2, 0.3, 2.4, 0.7, 3.1]);
    expect([...data.outputs[0].values]).toEqual([2.3, 3.1, 4.2]);
  });

  it("reads an R table with text row names and one without row names", () => {
    const named = rolesOf(readText("x1,x2,y\nr1,0.5,1.2,2.3\nr2,0.3,2.4,3.1\nr3,0.7,3.1,4.2\n", "r.csv"));
    expect(named.table.columns.map((c) => c.name)).toEqual(["Column A", "x1", "x2", "y"]);
    expect(named.table.notes.join(" ")).toContain("first column has no name");
    expect(named.inputs).toEqual(["x1", "x2"]);
    expect(named.outputs).toEqual(["y"]);
    expect([...readData(named.sheet, named.table, named.roles).x]).toEqual([0.5, 1.2, 0.3, 2.4, 0.7, 3.1]);

    const plain = rolesOf(readText("x1,x2,y\n0.5,1.2,2.3\n0.3,2.4,3.1\n0.7,3.1,4.2\n", "r.csv"));
    expect(plain.table.columns.map((c) => c.name)).toEqual(["x1", "x2", "y"]);
    expect(plain.inputs).toEqual(["x1", "x2"]);
    expect(plain.outputs).toEqual(["y"]);
  });

  it("reads an R table with a blank last output without shifting names", () => {
    const r = rolesOf(readText("x1,x2,y\n1,0.5,1.2,2.3\n2,0.3,2.4,\n3,0.7,3.1,4.2\n", "r.csv"));
    expect(r.table.columns.map((c) => c.name)).toEqual(["Column A", "x1", "x2", "y"]);
    expect(r.inputs).toEqual(["x1", "x2"]);
    expect(r.outputs).toEqual(["y"]);
    expect(r.table.notes.join(" ")).toContain("R's write.table layout");
    expect(findRowProblems(r.sheet, r.table, r.roles).map((p) => p.row)).toEqual([2]);
    const data = readData(r.sheet, r.table, r.roles, new Set([2]));
    expect([...data.x]).toEqual([0.5, 1.2, 0.7, 3.1]);
    expect([...data.outputs[0].values]).toEqual([2.3, 4.2]);
  });

  it("reads a two-column R write.table table", () => {
    const r = rolesOf(readText("value\n1,2.5\n2,3.5\n3,4.5\n", "r.csv"));
    expect(r.table.headerRow).toBeNull();
    expect(r.table.columns.map((c) => c.name)).toEqual(["Column A", "Column B"]);
    expect(r.inputs).toEqual(["Column A"]);
    expect(r.outputs).toEqual(["Column B"]);
    expect(findRowProblems(r.sheet, r.table, r.roles).map((p) => p.row)).toEqual([0]);
    const data = readData(r.sheet, r.table, r.roles, new Set([0]));
    expect([...data.x]).toEqual([1, 2, 3]);
    expect([...data.outputs[0].values]).toEqual([2.5, 3.5, 4.5]);
  });

  it("does not treat a trailing comma file as R layout when the last column is empty", () => {
    const r = rolesOf(readText("x1,x2,y\n0.37,2.5,2.75,\n0.41,2.6,2.85,\n", "r.csv"));
    expect(r.table.columns.map((c) => c.name)).toEqual(["x1", "x2", "y"]);
  });

  it("reads a header longer than every data row, and keeps one ragged row", () => {
    const long = rolesOf(readText("a,b,c,d\n1,2,3\n4,5,6\n", "x.csv"));
    expect(long.table.columns.map((c) => c.name)).toEqual(["a", "b", "c", "d"]);
    expect(long.inputs).toEqual(["a", "b"]);
    expect(long.outputs).toEqual(["c"]);
    expect(long.ignored).toEqual(["d"]);

    const ragged = rolesOf(readText("a,b,y\n1,2,3\n1,2,3,4\n4,5,6\n", "x.csv"));
    expect(findColumnProblems(ragged.table, ragged.roles)).toEqual([]);
    expect(findRowProblems(ragged.sheet, ragged.table, ragged.roles)).toEqual([
      { row: 2, inputsFit: false, problems: ["Row 3 has a different number of cells from the other rows, so values may be in the wrong column."] },
    ]);
  });

  it("restores one ragged row with a note in an extra cell", () => {
    const r = rolesOf(readText("a,b,y\n1,2,3\n1,2,3,note\n4,5,6\n", "x.csv"));
    expect(findColumnProblems(r.table, r.roles)).toEqual([]);
    expect(findRowProblems(r.sheet, r.table, r.roles).map((p) => p.row)).toEqual([2]);
    const data = readData(r.sheet, r.table, r.roles, new Set([2]));
    expect([...data.x]).toEqual([1, 2, 4, 5]);
  });

  it("finds the header below title rows and keeps spreadsheet row numbers", () => {
    const t = readText(`Campaign 2026\nExported by LIMS\n\n${LAB.replace("75.25", "n/a")}`, "t.csv");
    const r = rolesOf(t);
    expect(r.table.headerRow).toBe(3);
    expect(findRowProblems(r.sheet, r.table, r.roles)).toEqual([
      { row: 5, inputsFit: false, problems: ['D6 (Temperature (°C)) holds "n/a", not a number.'] },
    ]);
  });

  it("handles a table without a header", () => {
    const r = rolesOf(readText("1.5,2,3\n4,5.5,6\n7,8,9.5\n", "x.csv"));
    expect(r.table.headerRow).toBeNull();
    expect(r.table.dataRows).toHaveLength(3);
    expect(r.outputs).toEqual(["Column C"]);
  });

  it("keeps quotes, line breaks and delimiters inside fields", () => {
    const t = readText('"Flow, inlet","say ""hi""",y\r\n1,2,"a\nb"\r\n', "x.csv");
    expect(t.sheets[0].rows).toEqual([["Flow, inlet", 'say "hi"', "y"], ["1", "2", "a\nb"]]);
    expect(() => readText('a,b\n1,"2\n', "x.csv")).toThrow("Row 2 opens a quote");
  });

  it("reports shifted rows and blank rows instead of hiding them", () => {
    const r = rolesOf(readText("a,b,y\n1,2,3\n\n1,5,2,3\n4,5,6\n", "x.csv"));
    expect(findRowProblems(r.sheet, r.table, r.roles).map((p) => p.row)).toContain(3);
    expect(r.table.notes).toContain("1 blank row was skipped.");
  });

  it("renames duplicate and unnamed columns out loud", () => {
    const { table } = rolesOf(readText("a,a,\n1,2,3\n4,5,6\n", "x.csv"));
    expect(table.columns.map((c) => c.name)).toEqual(["a", "a (2)", "Column C"]);
    expect(table.notes).toHaveLength(2);
  });

  it("falls back to Windows-1252 and says so", async () => {
    const t = await openTable(Uint8Array.from([0x54, 0xb0, 0x2c, 0x79, 0x0a, 0x31, 0x2c, 0x32]).buffer, "w.csv");
    expect(t.sheets[0].rows[0]).toEqual(["T°", "y"]);
    expect(t.notes.join()).toContain("Windows-1252");
  });

  it("names the cause of a space-separated table", () => {
    expect(() => readText("x1 x2 y\n1 2 3\n4 5 6\n", "space.txt")).toThrow("columns separated by spaces");
    expect(() => readText("x1 x2\none two\n", "words.txt")).not.toThrow();
  });

  it("names R write.table with quotes or without, and leaves single columns and text alone", () => {
    const quoted = '"T" "c" "Yield"\n"1" 87 2.416 43.182\n"2" 68 1.064 17.377\n';
    const noQuote = "T c y\n1 60 0.00 0\n2 61 0.10 1\n3 62 0.20 4\n";
    expect(() => readText(quoted, "r.txt")).toThrow("columns separated by spaces");
    expect(() => readText(noQuote, "r.txt")).toThrow("columns separated by spaces");

    const single = readText("y\n1\n2\n3\n", "one.csv");
    expect(single.sheets[0].rows).toEqual([["y"], ["1"], ["2"], ["3"]]);
    const text = readText("note\nhello world\nfoo bar\n", "text.txt");
    expect(text.sheets[0].rows).toEqual([["note"], ["hello world"], ["foo bar"]]);
  });

  it("picks the delimiter from the body, not the title", () => {
    expect(detectDelimiter("Runs; exported, today, by, me\na\tb\n1\t2\n3\t4\n5\t6\n")).toBe("\t");
  });
});

describe("readNumber", () => {
  it.each<[Cell, string]>([
    [null, "is blank"],
    ["  ", "is blank"],
    ["45%", "Remove the % sign"],
    ["Infinity", "not a number"],
    ["0x10", "not a number"],
    [true, "TRUE"],
    [{ note: "error", text: "#DIV/0!" }, "the error #DIV/0!"],
    [{ note: "date", text: "2026-01-05" }, "a date"],
  ])("explains %j", (cell, want) => {
    expect(readNumber(cell, "point")).toContain(want);
  });

  it("accepts a Unicode minus", () => {
    expect(readNumber("\u22122.5", "point")).toBe(-2.5);
  });
});

describe("workbooks", () => {
  it("keeps sheets, dates, errors and unsaved formulas visible", async () => {
    const bytes = await writeXlsx({
      sheets: [
        { name: "Notes", rows: [["read me"]] },
        {
          name: "Runs",
          rows: [["a", "when", "y"], [1.5, new Date(Date.UTC(2026, 0, 2)), { formula: "A2*2" }], [2, null, { formula: "A3*2", formulaResult: 4 }]],
        },
      ],
    });

    const t = await openTable(new Uint8Array(bytes).buffer, "b.xlsx");
    expect(t.sheets.map((s) => s.name)).toEqual(["Notes", "Runs"]);
    const [, first, second] = t.sheets[1].rows;
    expect(first[1]).toEqual({ note: "date", text: "2026-01-02" });
    expect(isNote(first[2]) && first[2].note).toBe("formula");
    expect(second[2]).toBe(4);
  });

  it("stops a zip bomb, also when the zip lies about its size", async () => {
    const body = new Uint8Array(3_000_000);
    await expect(checkZip(zip("xl/a.xml", body), 1_000_000)).rejects.toThrow("MB of data once unzipped");
    await expect(checkZip(zip("xl/a.xml", body, 10), 1_000_000)).rejects.toThrow("MB of data once unzipped");
    await expect(checkZip(zip("xl/a.xml", body), 4_000_000)).resolves.toBeUndefined();
  });

  it("refuses other formats with a next step", async () => {
    await expect(openTable(zip("a.txt", new Uint8Array(9)).buffer, "a.xlsx")).rejects.toThrow("not an Excel workbook");
    await expect(openTable(Uint8Array.from([0xd0, 0xcf, 0x11, 0xe0]).buffer, "a.xlsx")).rejects.toThrow("save it as .xlsx");
    await expect(openTable(Uint8Array.from([97, 0, 98]).buffer, "a.csv")).rejects.toThrow("not a text table");
    expect(refuseFile("m.pkl", 5)).toContain("can run code");
    expect(refuseFile("big.csv", 1e12)).toContain("limit");
    expect(refuseFile("a.csv", 0)).toContain("empty");
  });
});

describe("ranges and checks", () => {
  it("rounds outward, never inward", () => {
    expect(roundOutward({ low: 60.07, high: 89.94 })).toEqual({ low: 60, high: 90 });
    expect(roundOutward({ low: 0.5031, high: 2.4982 })).toEqual({ low: 0.5, high: 2.5 });
    expect(roundOutward({ low: 1.02e-17, high: 8.95e-17 })).toEqual({ low: 1e-17, high: 9e-17 });

    for (const [low, high] of [
      [-3.1, 1e5], [1e-9, 3e-9], [0, 1], [-0.3, 0.3],
      [1.02e-17, 8.95e-17], [-8.95e-17, -1.02e-17], [1e-300, 2e-300],
      [1e300, 2e300], [1e-200, 1.000001e-200],
    ]) {
      const r = roundOutward({ low, high });
      expect(r.low).toBeLessThanOrEqual(low);
      expect(r.high).toBeGreaterThanOrEqual(high);
      expect(r.low).toBeLessThan(r.high);
    }
  });

  it("counts values outside a range and finds linked inputs", () => {
    const rows = Array.from({ length: 40 }, (_, i) => `${i},${2 * i + (i % 3)},${(i * 7) % 11},${i}`);
    const r = rolesOf(readText(`a,b,c,y\n${rows.join("\n").replace("0,0,0", "0.5,0,0")}`, "x.csv"));
    const data = readData(r.sheet, r.table, r.roles);
    expect(countOutside(data, 0, 0, 29)).toBe(10);
    expect(findLinkedInputs(data)[0]).toMatchObject({ a: "a", b: "b" });
    expect(findLinkedInputs(data)).toHaveLength(1);
  });

  it("asks for an input and an output", () => {
    const r = rolesOf(readText("a,y\n1,2\n3,5\n", "x.csv"));
    expect(findColumnProblems(r.table, r.roles)).toEqual([]);
    expect(findColumnProblems(r.table, new Map())).toHaveLength(2);
  });
});

describe("exports", () => {
  it("makes formula-like text harmless and round-trips it", () => {
    expect(csvCell('=HYPERLINK("http://x","y")')).toBe(`"'=HYPERLINK(""http://x"",""y"")"`);
    expect(["+1", "-x", "@a", "\tz"].map(csvCell).every((c) => /^"?'/.test(c))).toBe(true);
    expect(csvCell(-1.5)).toBe("-1.5");
    expect(matchName("'-x ")).toBe("-x");
  });

  it("never writes a formula to a workbook", async () => {
    const blob = await toWorkbook([{ name: "a/b", rows: [["=1+1", "@x"], ["-2+3", 1]] }]);
    const t = await openTable(await blob.arrayBuffer(), "x.xlsx");
    expect(t.sheets[0]).toMatchObject({ name: "a b", rows: [["=1+1", "@x"], ["-2+3", 1]] });
  });
});

describe("a design CSV without its study", () => {
  it("is recognised by a run_id column at any position", () => {
    const recognised = (text: string) => looksLikeDesignCsv(interpretSheet(readText(text, "runs.csv").sheets[0]));
    expect(recognised("run_id,x1,y\n0,1,2\n1,3,4\n3,5,6\n")).toBe(true);
    expect(recognised("note,run_id,x1,y\nok,2,1,2\nok,0,3,4\n")).toBe(true);
    expect(recognised("a,x1,y\n0,1,2\n1,3,4\n")).toBe(false);
  });
});

describe("the sampling design comes back", () => {
  const problem: ProblemSpec = {
    names: ["Flow, inlet", "=T"],
    marginals: [{ kind: "uniform", low: 0, high: 10 }, { kind: "gaussian", mean: 5, variance: 4 }],
  };

  let design: GeneratedDesign;
  let recipe: DesignRecipe;

  beforeAll(async () => {
    await initJax();
    const config = { baseN: 64, calcSecondOrder: false, seed: 3 };
    design = generateDesign("sobol", problem, config);
    recipe = { method: "sobol", config, problem, outputs: ["y"] };
  });

  const model = (id: number) => design.samples[id * 2] + 3 * design.samples[id * 2 + 1];

  const filled = (change: (rows: (string | number | null)[][]) => (string | number | null)[][] = (r) => r) => {
    const [head, ...rows] = runTable(design, ["y"]);

    return readText(toCsv([head, ...change(rows.map((r) => [...r.slice(0, 3), model(Number(r[0]))]))]), "back.csv");
  };

  const match = (t: RawTable) => {
    const r = rolesOf(t, { inputs: problem.names });

    return { ...r, match: matchRuns(r.sheet, r.table, r.roles, design) };
  };

  it("gives the same indices after a shuffle as in run order", () => {
    const m = match(filled((rows) => [...rows].sort((a, b) => Number(a[3]) - Number(b[3]))));
    expect(m.outputs).toEqual(["y"]);
    expect(m.match).toMatchObject({ how: "run_id", errors: [], missing: [] });
    const all = Array.from({ length: design.nRuns }, (_, i) => i);
    const columns = readRunOutputs(m.sheet, m.table, m.roles, m.match, all);
    const direct = Float64Array.from(all, model);
    const a = analyzeGenerated(jaxKernels, design, { columns, rowCount: all.length, label: "" });
    const b = analyzeGenerated(jaxKernels, design, { columns: [{ output: "y", time: 0, values: direct }], rowCount: all.length, label: "" });
    a.slices[0].columns.forEach((c, k) => c.values.forEach((v, i) => expect(v).toBeCloseTo(b.slices[0].columns[k].values[i], 10)));
  });

  it("matches by inputs when run_id is gone, also after rounding", () => {
    const blankIds = match(filled((rows) => rows.map((r) => [null, ...r.slice(1)])));
    expect(blankIds.match.errors[0]).toContain("(run_id) is blank");

    const round = (id: number, j: number) => Number(design.samples[id * 2 + j].toFixed(5));

    const rows = Array.from({ length: design.nRuns }, (_, i) => {
      const id = design.nRuns - 1 - i;

      return [round(id, 0), round(id, 1), model(id)];
    });

    const n = match(readText(toCsv([[...problem.names, "y"], ...rows]), "bare.csv"));
    expect(n.match).toMatchObject({ how: "inputs", errors: [], missing: [] });
    expect([n.match.rowOfRun[0], n.match.rowOfRun[design.nRuns - 1]]).toEqual([design.nRuns, 1]);
  });

  it("reports changed inputs, duplicates, strangers and missing runs", () => {
    const changed = match(filled((rows) => rows.map((r, i) => (i === 4 ? [r[0], 999, r[2], r[3]] : r))));
    expect(changed.match.errors[0]).toContain("B6 (Flow, inlet) is 999, but run 4 asked for");
    expect(match(filled((rows) => [...rows, rows[7]])).match.errors[0]).toContain("Run 7 is in the table twice");
    expect(match(filled((rows) => rows.map((r, i) => (i === 0 ? [9999, ...r.slice(1)] : r)))).match.errors[0]).toContain("run_id 9999");
    const gaps = match(filled((rows) => rows.slice(2).map((r, i) => (i === 0 ? [...r.slice(0, 3), null] : r))));
    expect(gaps.match).toMatchObject({ errors: [], missing: [0, 1, 2] });
  });

  it("keeps one returned row with an extra note cell", () => {
    const t = filled((rows) => rows.map((r, i) => (i === 3 ? [...r, "note"] : r)));
    const r = rolesOf(t, { inputs: problem.names });
    expect(findColumnProblems(r.table, r.roles)).toEqual([]);
    const m = matchRuns(r.sheet, r.table, r.roles, design);
    expect(m.errors).toContain("Row 5 has a different number of cells from the other rows, so values may be in the wrong column.");
  });

  it("falls back to row order only when the count fits", () => {
    const only = match(readText(`y\n${Array.from({ length: design.nRuns }, (_, i) => model(i)).join("\n")}`, "y.csv"));
    expect(only.match).toMatchObject({ how: "order", errors: [], missing: [] });
    expect(match(readText("y\n1.5\n2\n3\n", "y.csv")).match.errors[0]).toContain("no run_id column");
  });

  it("draws a random sample from the ranges, reopens it from the workbook and matches its rows", async () => {
    const config = { nSamples: 4000, seed: 5 };
    const random = generateDesign("random", problem, config);
    const column = (j: number) => Array.from({ length: random.nRuns }, (_, i) => random.samples[i * 2 + j]);
    const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
    const [flow, normal] = [column(0), column(1)];
    const centre = [mean(flow), mean(normal)];
    const spread = [flow, normal].map((v, j) => Math.sqrt(mean(v.map((x) => (x - centre[j]) ** 2))));
    expect(random.nRuns).toBe(4000);
    expect(flow.every((v) => v >= 0 && v <= 10)).toBe(true);
    // Five standard errors: 10 / sqrt(12 n), 2 / sqrt(n) and 2 / sqrt(2 n).
    expect(Math.abs(centre[0] - 5)).toBeLessThan(0.23);
    expect(Math.abs(centre[1] - 5)).toBeLessThan(0.16);
    expect(Math.abs(spread[1] - 2)).toBeLessThan(0.12);
    const product = flow.map((v, i) => (v - centre[0]) * (normal[i] - centre[1]));
    expect(Math.abs(mean(product) / spread[0] / spread[1])).toBeLessThan(0.08);
    expect(generateDesign("random", problem, { ...config, seed: 6 }).samples.slice(0, 4)).not.toEqual(random.samples.slice(0, 4));

    const t = await openTable(await (await toWorkbook(runWorkbook(random, { method: "random", config, problem, outputs: ["y"] }))).arrayBuffer(), "runs.xlsx");
    const back = findRecipe(t);
    expect(back).toMatchObject({ method: "random", config, outputs: ["y"] });
    expect([...generateDesign(back!.method, back!.problem, back!.config).samples]).toEqual([...random.samples]);

    const [head, ...rows] = runTable(random, ["y"]);
    const table = readText(toCsv([head, ...rows.slice(10).reverse().map((r) => [...r.slice(0, 3), 1])]), "back.csv");
    const r = rolesOf(table, { inputs: problem.names });
    expect(matchRuns(r.sheet, r.table, r.roles, random)).toMatchObject({ how: "run_id", errors: [], missing: Array.from({ length: 10 }, (_, i) => i) });
  });

  it("reopens a study from the workbook, and refuses a tampered one", async () => {
    const t = await openTable(await (await toWorkbook(runWorkbook(design, recipe))).arrayBuffer(), "runs.xlsx");
    const back = findRecipe(t);
    expect(back).toEqual({ ...recipe, problem: { ...problem, marginals: [problem.marginals[0], { ...problem.marginals[1], low: undefined, high: undefined }] } });
    expect([...generateDesign(back!.method, back!.problem, back!.config).samples]).toEqual([...design.samples]);

    const tamper = (change: Partial<DesignRecipe>) =>
      findRecipe({ ...t, sheets: [{ name: "About", hidden: false, raggedRows: [], rows: [["Study settings (do not edit)", JSON.stringify({ app: "jaxgsa-studio", version: 1, ...recipe, ...change })]] }] });

    expect(tamper({})).not.toBeNull();
    expect(tamper({ config: { baseN: 2 ** 40, calcSecondOrder: false, seed: 0 } })).toBeNull();
    expect(tamper({ problem: { names: ["a"], marginals: [{ kind: "uniform", low: 2, high: 1 }] } })).toBeNull();
    expect(tamper({ outputs: undefined })).toBeNull();

    // Every field is in range, but together they ask for 3 GB.
    const names = Array.from({ length: 20 }, (_, i) => `x${i}`);
    const wide = { names, marginals: names.map(() => ({ kind: "uniform" as const, low: 0, high: 1 })) };
    expect(tamper({ method: "efast", problem: wide, config: { nPerCurve: 1_000_000, M: 4, seed: 1 } })).toBeNull();
    expect(tamper({ method: "efast", problem: wide, config: { nPerCurve: 2_000, M: 4, seed: 1 } })).not.toBeNull();
    expect(tamper({ outputs: Array.from({ length: 5_000 }, (_, i) => `y${i}`) })).toBeNull();
    expect(tamper({ outputs: ["y", "y"] })).toBeNull();
  });

  it("exports results with the ranges and the rows left out", async () => {
    const x = design.samples;
    const y = { columns: [{ output: "y", time: 0, values: Float64Array.from({ length: design.nRuns }, (_, i) => model(i)) }], rowCount: design.nRuns, label: "" };
    const results = [analyzeCloud(jaxKernels, "pce", problem, x, y, 2), analyzeCloud(jaxKernels, "pawn", problem, x, y, 2)].map((r) => ({ ...r, engine: "jax", milliseconds: 20 }));
    const sheets = resultsWorkbook(results, { source: "a.csv", problem, rowsUsed: design.nRuns, leftOut: ["B3 is blank."], version: "1.3.1", data: [["Row", "x", "y"], [2, 1, 3]] });
    expect(sheets.map((s) => s.name)).toEqual(["pce", "pawn", "About", "Data"]);
    expect(sheets[2].rows).toContainEqual([null, "B3 is blank."]);
    expect(sheets[2].rows).toContainEqual(["engine", "jax"]);
    expect(resultsTable(results)).toHaveLength(1 + 2 * 2 + 2);
    expect(sheets[2].rows).toContainEqual(["intervals", "not computed"]);
  });

  it("exports the ends of the intervals, and leaves them empty until they are there", () => {
    const column = { key: "S1", label: "S1", values: Float64Array.of(0.4, 0.1) };
    const run = { level: 0.95, resamples: 1000, seed: 0, milliseconds: 5, droppedDraws: 0, weakDraws: 0, outputs: 1 };

    const results = [{
      method: "pce", parameters: ["a", "b"], notes: [], settings: {}, engine: "jax", milliseconds: 1, intervals: run,
      slices: [
        { output: "y", time: 0, columns: [{ ...column, low: Float64Array.of(0.3, NaN), high: Float64Array.of(0.5, NaN) }] },
        { output: "z", time: 0, columns: [column] },
      ],
    }];

    expect(resultsTable(results).map((r) => r.slice(4))).toEqual([
      ["index", "value", "low", "high", "engine"],
      ["S1", 0.4, 0.3, 0.5, "jax"],
      ["S1", 0.1, "not available", "not available", "jax"],
      ["S1", 0.4, null, null, "jax"],
      ["S1", 0.1, null, null, "jax"],
    ]);

    const [sheet, about] = resultsWorkbook(results, { source: "", problem, rowsUsed: 2, leftOut: [], version: "1", data: [] });
    expect(sheet.rows[0]).toEqual(["method", "output", "time", "input", "S1", "S1 low", "S1 high"]);
    expect(about.rows).toContainEqual(["intervals", "low and high are 95% bootstrap intervals from 1000 resamples (seed 0), for 1 of 2 outputs"]);
  });
});

describe("hostile files", () => {
  const LONG = 20_000;

  it("refuses a workbook that points to a second list of entries", async () => {
    const bytes = new Uint8Array(await (await toWorkbook([{ name: "a", rows: [["x"], [1]] }])).arrayBuffer());
    const view = new DataView(bytes.buffer);
    let end = bytes.length - 22;

    while (view.getUint32(end, true) !== 0x06054b50) end--;

    for (const [offset, write] of [
      [10, () => view.setUint16(end + 10, 0xffff, true)],
      [12, () => view.setUint32(end + 12, 0xffffffff, true)],
      [16, () => view.setUint32(end + 16, 0xffffffff, true)],
    ] as const) {
      const before = bytes.slice();
      write();
      await expect(openTable(bytes.slice().buffer, "a.xlsx"), `at ${offset}`).rejects.toThrow(/Zip64/);
      bytes.set(before);
    }

    await expect(openTable(bytes.slice().buffer, "a.xlsx")).resolves.toBeDefined();
  });

  it("stops at the first row that is too wide, also when the extra cells are blank", () => {
    expect(() => readText(`a${",".repeat(LONG)}\n1\n`, "a.csv")).toThrow(/columns\. The limit is 5000/);
  });

  it("limits the number of rows", () => {
    expect(() => readText("1\n".repeat(1_048_577), "a.csv")).toThrow(/more than 1,048,576 rows/);
  });
});

describe("tables that are easy to misread", () => {
  const read = (text: string, known?: { inputs: string[]; outputs: string[] }) => {
    const sheet = readText(text, "a.csv").sheets[0];
    const table = interpretSheet(sheet);
    const guesses = guessRoles(sheet, table, known);
    const roles = new Map([...guesses].map(([i, g]) => [i, g.role]));
    const named = (role: string) => table.columns.filter((c) => roles.get(c.index) === role).map((c) => c.name);

    return { sheet, table, roles, inputs: named("input"), outputs: named("output"), doubts: [...guesses.values()].flatMap((g) => g.doubt ?? []) };
  };

  it("asks about summary rows below the data, but not about a level called max", () => {
    const stats = read("s,a,y\nS1,6,4\nS2,7,5\nS3,8,6\nAverage,7,5\nMax,8,6\n");
    expect(findRowProblems(stats.sheet, stats.table, stats.roles).map((p) => p.row)).toEqual([4, 5]);
    const levels = read("level,a,y\nmin,6,4\nmax,7,5\nmin,8,6\nmax,7,7\n");
    expect(findRowProblems(levels.sheet, levels.table, levels.roles)).toEqual([]);
  });

  it("finds result words inside snake_case and camelCase names", () => {
    expect(read("temp,cat,product_yield,purityPct\n6,1,41,92\n7,3,52,94\n8,2,61,95\n").outputs).toEqual(["product_yield", "purityPct"]);
  });

  it("says when a role follows only from the position", () => {
    expect(read("t,yield,pressure\n6,41,2\n7,52,5\n8,61,3\n").doubts[0]).toContain('"pressure" is used as an output only because');
    expect(read("t,IC50,EC50\n6,41,2\n7,52,5\n8,61,3\n").doubts[0]).toContain("No column name sounds like a result");
    expect(read("t,p,yield\n6,41,2\n7,52,5\n8,61,3\n").doubts).toEqual([]);
  });

  it("ignores sample and replicate numbers, but keeps an input that goes 0, 1, 2", () => {
    const t = read("Sample,Replicate,Time (h),Yield\n101,1,0,41\n103,2,1,52\n108,1,2,61\n");
    expect(t.inputs).toEqual(["Time (h)"]);
    expect(t.doubts[0]).toContain("goes up by 1");
  });

  it("says that thousands commas keep a column out, and that a header is missing", () => {
    expect(read('cost,t,yield\n"1,234",6,4\n"2,500",7,5\n"3,750",9,6\n').doubts[0]).toContain('"1,234" can mean two different numbers');
    expect(read("s,0,5,10\nA,1,2,3\nB,2,4,3\nC,4,4,5\n").table.notes[0]).toContain("No row with column names");
  });

  it("names a percent column and does not use another column as output", () => {
    const r = rolesOf(readText("T,c,Yield\n87,2.42,43.2%\n68,1.06,17.4%\n73,0.81,20.8%\n", "x.csv"));
    expect(r.outputs).toEqual([]);
    expect(r.guess.get(2)?.doubt).toBe('"Yield" is ignored, because its cells are not plain numbers, such as "43.2%". To use the column, write plain numbers in your file.');
    expect(findColumnProblems(r.table, r.roles)).toContain("Choose at least one output column.");
  });

  it.each([
    ["text", "pass", "fail"],
    ["empty", "", ""],
    ["constant", "100", "100"],
  ])("does not use an input as output when the result column is %s", (_name, a, b) => {
    const table = (purity: string[]) => read([`T,c,Yield${purity[0]}`, `87,2.42,${a}${purity[1]}`, `68,1.06,${b}${purity[2]}`, `73,0.81,${a}${purity[3]}`].join("\n"));
    const lost = table(["", "", "", ""]);
    expect([lost.inputs, lost.outputs, lost.doubts]).toEqual([["T", "c"], [], []]);
    expect(findColumnProblems(lost.table, lost.roles)).toEqual(["Choose at least one output column."]);

    const other = table([",Purity", ",92", ",94", ",95"]);
    expect(other.outputs).toEqual(["Purity"]);
    expect(findColumnProblems(other.table, other.roles)).toEqual([]);
  });

  it.each([
    ["thousands commas", 'P,c,yield\n"106,256.95",1.591,37.84\n"106,710.43",0.959,47.54\n"108,403.82",0.874,82.25\n', "P"],
    ["thousands points", "P;c;yield\n106.256,95;1,591;37,84\n106.710,43;0,959;47,54\n108.403,82;0,874;82,25\n", "P"],
    ["units", "T,c,Yield\n87 °C,2.42,43.2\n68 °C,1.06,17.4\n73 °C,0.81,20.8\n", "T"],
    ["apostrophe thousands", "P;c;Yield\n8'127;2,42;43,18\n1'195;1,06;17,38\n4'917;0,81;20,76\n", "P"],
    ["narrow space thousands", "P;c;Rendement\n8\u202f127;2,42;43,18\n1\u202f195;1,06;17,38\n4\u202f917;0,81;20,76\n", "P"],
    ["D exponent", "T,c,Yield\n87,2.4159D+00,43.18\n68,1.0639D+00,17.38\n73,8.0856D-01,20.76\n", "c"],
  ])("names a %s column", (_name, text, column) => {
    const r = rolesOf(readText(text, "x.csv"));
    const doubt = [...r.guess.values()].find((g) => g.doubt?.startsWith(`"${column}"`))?.doubt;
    expect(doubt).toContain("its cells are not plain numbers");
  });

  it("names formula cells without saved results and does not use another column as output", async () => {
    const bytes = await writeXlsx({
      sheets: [{
        name: "Sheet1",
        rows: [
          ["Durchlauf", "T", "c", "Yield"],
          ["", "°C", "g/L", "%"],
          [1, 87, 2.4, { formula: "B3*2" }],
          [2, 68, 1.1, { formula: "B4*2" }],
          [3, 73, 0.8, { formula: "B5*2" }],
        ],
      }],
    });

    const r = rolesOf(await openTable(new Uint8Array(bytes).buffer, "formula.xlsx"));
    expect(r.outputs).toEqual([]);
    expect(r.guess.get(3)?.doubt).toContain('"Yield" is ignored, because its cells are not plain numbers, such as "=B3*2".');
  });

  it("does not name Reading options for an Excel table with grouped text", async () => {
    const bytes = await writeXlsx({
      sheets: [{
        name: "Sheet1",
        rows: [["P", "Q", "Yield"], ["662", "1.451", 4], ["859", "8.352", 5], ["1.048", "1.195", 6]],
      }],
    });

    const r = rolesOf(await openTable(new Uint8Array(bytes).buffer, "mixed.xlsx"));
    expect(findColumnProblems(r.table, r.roles, false, false)[0]).toContain(
      '"P" mixes whole numbers such as "662" with numbers such as "1.048", so the point can mean decimals or thousands. Ignore the column to continue.',
    );
    expect(findColumnProblems(r.table, r.roles)[0]).toContain("Set Decimals under Reading options");
  });

  it("stops when the last two columns have no name, but not for trailing separators", () => {
    const problems = (text: string) => {
      const t = read(text);

      return findColumnProblems(t.table, t.roles);
    };

    expect(problems("T,c,Ausbeute\n87,2,42,43,18\n68,1,06,17,38\n73,0,81,20,76\n")[0]).toContain("The last two columns have no name");
    expect(problems("a,b,y\n1,2,3,,\n5,6,7,,\n8,1,2,,\n")).toEqual([]);
  });

  it("ignores a row counter without a name, also with a label below it or a failed run", () => {
    expect(read(",T,Yield\n1,60,4\n2,70,failed\n3,65,6\nAverage,65,5\n").inputs).toEqual(["T"]);
  });

  it("calls a returned result column empty only when it is", () => {
    const problems = (cells: string[]) => {
      const t = read(`run_id,x,y\n${cells.map((c, i) => `${i},${i / 2},${c}`).join("\n")}`, { inputs: ["x"], outputs: ["y"] });

      return findColumnProblems(t.table, t.roles, true);
    };

    expect(problems(["", "", ""])[0]).toContain("still empty");
    expect(problems(["2.7%", "5.8%", "0.5%"])).toEqual([expect.stringContaining('"y" does not hold numbers. The studio can only use plain numbers')]);
  });

  it("reads a returned table whose names R changed, and leaves extra columns alone", () => {
    const known = { inputs: ["Temperature (°C)", "Catalyst (g/L)"], outputs: ["Yield (%)", "Purity"] };
    const t = read("run_id,Temperature...C.,Catalyst..g.L.,Yield....,elapsed\n0,60,1,4,9\n1,70,2,5,7\n2,80,3,7,8\n", known);
    expect(t.inputs).toEqual(["Temperature...C.", "Catalyst..g.L."]);
    expect(t.outputs).toEqual(["Yield...."]);
    expect(t.doubts[0]).toContain('"elapsed" is not part of your study');
    expect(findMissingColumns(t.table, [...known.inputs, "pH"], known.outputs, "run_id")).toEqual([
      expect.stringContaining('does not hold "pH"'),
      expect.stringContaining('the result "Purity"'),
    ]);
  });
});
