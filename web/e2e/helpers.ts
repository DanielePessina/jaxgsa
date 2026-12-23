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

export const LAB_INPUTS = "Temperature (°C), Catalyst (g/L), Residence time (min), pH";

export interface ResultRow {
  method: string;
  output: string;
  time: string;
  input: string;
  index: string;
  value: number;
}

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

  get compute(): Locator {
    return this.button(/ompute( \(|$)/);
  }

  /** The line above the table that names the columns of one kind. */
  summary(kind: "Inputs" | "Outputs" | "Ignored"): Locator {
    return this.page.locator("dl > div").filter({ hasText: new RegExp(`^${kind}`) }).locator("dd");
  }

  async drop(upload: UploadFile | string): Promise<void> {
    await this.page.getByLabel(/^(Drop (your table|the filled-in table) here|Replace this table)$/).setInputFiles(upload);
  }

  async chooseMethods(names: string[]): Promise<void> {
    for (const box of await this.page.getByRole("checkbox").all()) {
      const label = await box.evaluate((el) => el.closest("label")?.querySelector("span > span")?.textContent ?? "");

      if (label !== "" && (await box.isEnabled())) await box.setChecked(names.includes(label));
    }
  }

  async run(): Promise<void> {
    await this.compute.click();
    await expect(this.button("CSV")).toBeVisible({ timeout: 150_000 });
  }

  async download(name: string): Promise<{ name: string; bytes: Buffer }> {
    const [dl] = await Promise.all([this.page.waitForEvent("download"), this.button(name).click()]);

    return { name: dl.suggestedFilename(), bytes: await readFile(await dl.path()) };
  }

  async results(): Promise<ResultRow[]> {
    const { bytes } = await this.download("CSV");

    return fromText(bytes.toString("utf8"))
      .slice(1)
      .map(([method, output, time, input, index, value]) => ({ method, output, time, input, index, value: Number(value) }));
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
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await use(studio);
  },
});

export { expect };
