/**
 * Runs the checks of worker.ts in a browser, on a production build:
 * `node web/test/run.mjs [chrome | chromium | firefox | webkit]`.
 *
 * It borrows Vite, Playwright and the studio's functions from the repository's `web` folder, so run
 * `npm ci` there first. It writes nothing outside a temporary folder.
 */
import { mkdtempSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = fileURLToPath(new URL(".", import.meta.url));
const repository = fileURLToPath(new URL("../../../..", import.meta.url));
const studio = join(repository, "web");
const load = (name) => import(pathToFileURL(createRequire(join(studio, "package.json")).resolve(name)).href);
const { build, preview } = await load("vite");
const playwright = (await load("playwright-core")).default;
const name = process.argv[2] ?? "chrome";

const outDir = mkdtempSync(join(tmpdir(), "jaxgsa-blood-"));
const config = {
  configFile: false,
  root: here,
  logLevel: "warn",
  resolve: {
    alias: {
      "@goldens": join(repository, "goldens/v1.1.0"),
      "@jax-js/jax": join(studio, "node_modules/@jax-js/jax"),
      "@": join(studio, "src"),
    },
  },
  worker: { format: "es" },
  build: { outDir, emptyOutDir: true, target: "es2022", assetsInlineLimit: 0 },
};
let server;
let browser;

try {
  await build(config);
  server = await preview({ ...config, preview: { port: 0, host: "127.0.0.1" } });
  browser = await (name === "chrome" ? playwright.chromium.launch({ channel: name }) : playwright[name].launch());
  const page = await browser.newPage();
  page.on("pageerror", (error) => console.log(error.stack));
  await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/`);
  await page.waitForFunction(() => window.report, null, { timeout: 60_000 });
  const { checks, times, failure } = await page.evaluate(() => window.report);
  console.log(`${name} ${browser.version()}`);
  for (const { name: what, ok, detail } of checks) console.log(`${ok ? "ok  " : "FAIL"} ${what}  ${detail}`);
  console.table(times);
  if (failure) console.log(failure);
  process.exitCode = failure || checks.some(({ ok }) => !ok) ? 1 : 0;
} finally {
  await browser?.close();
  await server?.close();
  rmSync(outDir, { recursive: true, force: true });
}
