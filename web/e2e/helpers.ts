import { readFile } from "node:fs/promises";
import { expect, test as base, type Locator, type Page } from "@playwright/test";

/** The Ishigami function with the studio's constants (a = 7, b = 0.1). */
export function ishigami(x: readonly number[]): number {
  return Math.sin(x[0]) + 7 * Math.sin(x[1]) ** 2 + 0.1 * x[2] ** 4 * Math.sin(x[0]);
}

/** Exact Ishigami indices (a = 7, b = 0.1). */
export const ISHIGAMI = { S1: [0.3139, 0.4424, 0], ST: [0.5576, 0.4424, 0.2436] };

/** Small seeded generator, so a failing run can be replayed. */
export function seededRandom(seed: number): () => number {
  let a = seed;

  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffled<T>(items: readonly T[], random: () => number): T[] {
  const out = [...items];

  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }

  return out;
}

export type Grid = (string | number)[][];

/** Text table. Cells that hold the delimiter are quoted. */
export function toText(rows: Grid, delimiter = ","): string {
  const cell = (c: string | number) => {
    const text = String(c);

    return text.includes(delimiter) || text.includes('"') ? `"${text.replaceAll('"', '""')}"` : text;
  };

  return `${rows.map((r) => r.map(cell).join(delimiter)).join("\n")}\n`;
}

/** Reads what the studio writes: a byte order mark, CRLF, and no quoted cells. */
export function fromText(text: string): string[][] {
  return text.replace(/^\uFEFF/, "").trim().split(/\r?\n/).map((l) => l.split(","));
}

export interface UploadFile {
  name: string;
  mimeType: string;
  buffer: Buffer;
}

export function file(name: string, content: string | Buffer): UploadFile {
  return { name, mimeType: "application/octet-stream", buffer: Buffer.from(content) };
}

/** A lab export: an ID, text, a constant and free notes around the numbers. */
export function labTable(n = 300): Grid {
  const random = seededRandom(4);
  const round = (v: number) => Number(v.toFixed(3));

  const rows = Array.from({ length: n }, (_, i) => {
    const x = [60 + 30 * random(), 0.5 + 2 * random(), 10 + 30 * random(), 6 + 2 * random()].map(round);
    const rate = Math.exp((x[0] - 75) / 18) * x[1] ** 0.6;
    const y = 100 * (1 - Math.exp(-0.035 * rate * x[2])) - 3 * (x[3] - 7) ** 2;

    return [`EXP-${1000 + i}`, ["Ana", "Ben"][i % 2], ...x, 2, round(y), i % 40 === 0 ? "checked, twice" : "ok"];
  });

  return [["Sample ID", "Operator", "Temperature (°C)", "Catalyst (g/L)", "Residence time (min)", "pH", "Volume (L)", "Yield (%)", "Notes"], ...rows];
}

export const LAB_INPUTS = ["Temperature (°C)", "Catalyst (g/L)", "Residence time (min)", "pH"];

export interface ResultRow {
  method: string;
  output: string;
  time: string;
  input: string;
  index: string;
  value: number;
}

/** The inputs of a method, in order. */
export const inputsOf = (rows: ResultRow[]): string[] => [...new Set(rows.map((r) => r.input))];

/** Values of one index in input order. */
export function values(rows: ResultRow[], method: string, index: string, output?: string): number[] {
  const hits = rows.filter((r) => r.method === method && r.index === index && (output === undefined || r.output === output));
  expect(hits.length, `${method} ${index} is in the results`).toBeGreaterThan(0);

  return hits.map((r) => r.value);
}

export function expectClose(got: number[], want: number[], tolerance: number, what: string) {
  expect(got, what).toHaveLength(want.length);
  want.forEach((w, i) => expect(Math.abs(got[i] - w), `${what}[${i}]: ${got[i]} against ${w}`).toBeLessThanOrEqual(tolerance));
}

/** Page object. It records console errors, page errors and every request. */
export class Studio {
  readonly problems: string[] = [];
  readonly requests: string[] = [];

  constructor(readonly page: Page) {
    page.on("console", (m) => {
      if (m.type() === "error") this.problems.push(`[console.error] ${m.text()}`);
    });
    page.on("pageerror", (e) => this.problems.push(`[pageerror] ${e.message}`));
    page.on("request", (r) => this.requests.push(r.url()));
    page.on("requestfailed", (r) => this.problems.push(`[requestfailed] ${r.url()} ${r.failure()?.errorText ?? ""}`));
    page.on("response", (r) => {
      if (r.status() >= 400) this.problems.push(`[http ${r.status()}] ${r.url()}`);
    });
  }

  button(name: string | RegExp): Locator {
    return this.page.getByRole("button", { name });
  }

  get alerts(): Locator {
    return this.page.getByRole("alert");
  }

  /** The line above the table: rows, inputs and outputs. */
  get counts(): Locator {
    return this.page.getByRole("region", { name: "Table", exact: true }).locator("h2 + span");
  }

  /** How the studio takes the rows. */
  get sampling(): Locator {
    return this.page.getByRole("region", { name: "Table", exact: true }).getByText(/^Rows:/);
  }

  /** The names of the methods, to turn them on and off. It is one line until it opens. */
  get box(): Locator {
    return this.page.getByRole("region", { name: "Methods", exact: true });
  }

  /** The reasons why methods cannot use the table. The list stands in the box. */
  get reasons(): Locator {
    return this.box.getByRole("list", { name: "Methods left out" });
  }

  async openBox(): Promise<void> {
    await this.box.getByRole("button", { name: /^Methods/, expanded: false }).click();
  }

  /** The switch of one method in the box. */
  chip(method: string): Locator {
    return this.box.getByRole("button", { name: method, exact: true });
  }

  /** Every method that starts by itself is done. */
  get ready(): Locator {
    return this.page.getByRole("status").filter({ hasText: "Results are ready" });
  }

  async done(): Promise<void> {
    await expect(this.ready).toBeAttached({ timeout: 150_000 });
  }

  /** Open a file as the user would, and wait until its table is there. */
  async open(upload: UploadFile | string, name = upload instanceof Object ? upload.name : (upload.split("/").at(-1) ?? "")): Promise<void> {
    await this.page.getByLabel("Table file").setInputFiles(upload);
    await expect(this.page.getByRole("heading", { level: 1, name, exact: true })).toBeVisible();
  }

  /** Load an example with its outputs. The menu stands in the header, and on the page without a table. */
  async example(name = "Reactor"): Promise<void> {
    await this.button("Load an example").click();
    await this.page.getByRole("menuitem", { name: new RegExp(`^${name}`) }).click();
    await expect(this.page.getByRole("heading", { level: 1 })).toContainText(name);
  }

  /** Open the notes under the results. A new table closes them. */
  async about(): Promise<void> {
    await this.page.getByText(/^About these results/).click();
  }

  /** Open the page again, with the first example. */
  async restart(): Promise<void> {
    await this.page.reload();
    await this.example();
  }

  /** The header of a column, with its range. */
  header(name: string): Locator {
    return this.page.getByRole("columnheader").filter({ has: this.button(`Settings of ${name}`) });
  }

  /** The table of all inputs and methods. */
  get grid(): Locator {
    return this.page.getByRole("region", { name: "All inputs and methods" });
  }

  /** Open the page of one method, from the grid or from the page of another method. */
  async method(name: string): Promise<void> {
    const tab = this.page.getByRole("tab", { name, exact: true });
    const link = this.page.getByRole("button", { name: `Details of ${name}`, exact: true });
    await tab.or(link).click();
    await expect(this.button("All methods")).toBeVisible();
  }

  async allMethods(): Promise<void> {
    await this.button("All methods").click();
    await expect(this.grid).toBeVisible();
  }

  /** The methods of the grid, in their order. */
  async methods(): Promise<string[]> {
    const names = await this.page.getByRole("button", { name: /^Details of/ }).allTextContents();

    return names.map((n) => n.replace("Details of ", ""));
  }

  async choose(label: string, option: string): Promise<void> {
    await this.page.getByRole("combobox", { name: label, exact: true }).click();
    await this.page.getByRole("option", { name: option, exact: true }).click();
  }

  /** Open the settings of a column from its header. */
  async column(name: string): Promise<void> {
    await this.page.getByRole("button", { name: `Settings of ${name}` }).click();
    await expect(this.page.getByRole("dialog", { name, exact: true })).toBeVisible();
  }

  async closePopover(): Promise<void> {
    await this.page.keyboard.press("Escape");
    await expect(this.page.getByRole("dialog")).toHaveCount(0);
  }

  async download(click: () => Promise<void>): Promise<{ name: string; bytes: Buffer }> {
    const [dl] = await Promise.all([this.page.waitForEvent("download"), click()]);

    return { name: dl.suggestedFilename(), bytes: await readFile(await dl.path()) };
  }

  async export(kind: "Excel" | "CSV" | "image"): Promise<{ name: string; bytes: Buffer }> {
    await this.button("Export").click();

    return this.download(() => this.page.getByRole("menuitem", { name: new RegExp(kind) }).click());
  }

  /** All results as rows. Waits until they are ready. */
  async results(): Promise<ResultRow[]> {
    await this.done();
    const { bytes } = await this.export("CSV");

    return fromText(bytes.toString("utf8"))
      .slice(1)
      .map(([method, output, time, input, index, value]) => ({ method, output, time, input, index, value: Number(value) }));
  }

  /**
   * Make the matching requests fail. The returned function lets them pass again, after all work has stopped.
   * The route stays: Playwright can lose a request that is sent while `unroute` runs, and its worker then waits for ever.
   */
  async block(url: RegExp, spare?: RegExp): Promise<() => Promise<void>> {
    let blocked = true;
    await this.page.route(url, (route) => (blocked && !spare?.test(route.request().url()) ? route.abort() : route.continue()));

    return async () => {
      await expect(this.page.getByText(/^Computing/)).toHaveCount(0);
      blocked = false;
    };
  }

  /** Fail on any error, or on any request that leaves the site. */
  expectClean(): void {
    expect(this.problems, "console errors, page errors and failed requests").toEqual([]);
    const home = new URL(this.page.url()).origin;
    const away = this.requests.filter((u) => !u.startsWith(home) && !/^(?:data|blob):/.test(u));
    expect(away, "requests to other sites").toEqual([]);
  }
}

export const test = base.extend<{ studio: Studio }>({
  studio: async ({ page }, use) => {
    const studio = new Studio(page);
    await page.goto("/");
    // The tests start with the first example. `start.spec.ts` covers the page without a table.
    await studio.example();
    await use(studio);
  },
});

export { expect };
