/** The switch between the two engines: the same page and the same numbers, made by another engine. */

import AxeBuilder from "@axe-core/playwright";
import { expect, file, labTable, test, toText, type ResultRow } from "./helpers";

const RUST_FILE = /jaxgsa_rust.*\.wasm/;

/** Both engines must agree far below what the page shows. */
function expectSame(got: ResultRow[], want: ResultRow[]) {
  const name = (r: ResultRow) => [r.method, r.output, r.time, r.input, r.index].join(" ");
  expect(got.map(name).sort()).toEqual(want.map(name).sort());
  const byName = new Map(got.map((r) => [name(r), r.value]));

  for (const r of want) {
    const other = byName.get(name(r)) ?? NaN;
    expect(Math.abs(other - r.value), `${name(r)}: ${other} against ${r.value}`).toBeLessThanOrEqual(1e-8 + 1e-6 * Math.abs(r.value));
  }
}

test("engine: the switch keeps the table, the settings and the open method, and gives the same numbers", async ({ studio, page }) => {
  const table = labTable().map((r, i) => [...r, i === 0 ? "Purity result" : Number(r[7]) ** 2]);
  await studio.open(file("lab.csv", toText(table)));
  await studio.column("pH");
  await page.getByLabel("Lowest value").fill("5");
  await studio.closePopover();
  await studio.button("Plot Catalyst (g/L)").first().click();
  await studio.method("PAWN");
  const jax = await studio.results();
  await expect(page.getByText(/JAX computed this in/)).toBeVisible();
  expect(studio.requests.some((u) => RUST_FILE.test(u)), "the Rust file loads only when it is chosen").toBe(false);

  await page.getByRole("radio", { name: "JAX" }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByText(/Rust computed this in/)).toBeVisible();
  await expect(page.getByRole("tab", { name: "PAWN" })).toHaveAttribute("aria-selected", "true");
  await expect(studio.header("pH")).toContainText("5 to");
  expectSame(await studio.results(), jax);
  const csv = (await studio.export("CSV")).bytes.toString("utf8").trim().split(/\r?\n/).slice(1);
  expect(csv.every((line) => line.endsWith(",rust")), "the export names the engine").toBe(true);
  await studio.allMethods();
  await expect(studio.grid.getByRole("button", { name: "Plot Catalyst (g/L)" })).toHaveAttribute("aria-pressed", "true");

  await page.reload();
  await expect(page.getByRole("radio", { name: "Rust" })).toBeChecked();
  studio.expectClean();
});

test("engine: a browser that saved the Blood engine opens with Rust", async ({ studio, page }) => {
  await page.evaluate(() => localStorage.setItem("jaxgsa-studio:v2:engine", "blood"));
  await page.reload();
  await expect(page.getByRole("radio", { name: "Rust" })).toBeChecked();
  studio.expectClean();
});

for (const method of ["Sobol", "Morris", "Kucherenko", "eFAST"]) {
  test(`engine: ${method} gives the same numbers with both`, async ({ studio, page }) => {
    await studio.button("Generate a sampling design").click();
    await studio.choose("Fill in an example", "Ishigami");
    await page.getByRole("radio", { name: new RegExp(`^${method}`) }).check();
    await studio.button("Generate the design").click();
    await studio.button("Fill in the Ishigami example").click();
    const jax = await studio.results();
    expect(jax.some((r) => r.method === method.toLowerCase())).toBe(true);
    await page.getByRole("radio", { name: "Rust" }).click();
    await studio.method(method);
    await expect(page.getByText(/Rust computed this in/)).toBeVisible();
    expectSame(await studio.results(), jax);
    studio.expectClean();
  });
}

for (const scheme of ["light", "dark"] as const) {
  test(`engine: the Rust colours pass the accessibility checks in ${scheme} mode`, async ({ studio, page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await studio.restart();
    await page.getByRole("radio", { name: "Rust" }).click();

    const check = async (screen: string) => {
      await page.evaluate(() => Promise.all(document.getAnimations().flatMap((a) => (a.effect?.getComputedTiming().endTime === Infinity ? [] : [a.finished]))));
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect.soft(violations.map((v) => `${v.id}: ${v.nodes[0].html.slice(0, 200)} ${v.nodes[0].failureSummary}`), screen).toEqual([]);
    };

    await studio.done();
    await check("example");
    await studio.method("PCE");
    await check("one method");
    const broken = labTable();
    broken[5][2] = "";
    await studio.open(file("lab.csv", toText(broken)));
    await expect(studio.alerts).toBeVisible();
    await check("problems");
    await studio.button("Generate a sampling design").click();
    await studio.button("Generate the design").click();
    await expect(page.getByText("Give this a name.").first()).toBeVisible();
    await check("form with errors");
  });
}

test("engine: a blocked Rust file shows one message and offers JAX, keeping results", async ({ studio, page }) => {
  await studio.done();
  const before = await studio.results();
  await page.route(RUST_FILE, (route) => (/[?&]import/.test(route.request().url()) ? route.continue() : route.abort()));
  await page.getByRole("radio", { name: "Rust" }).click();

  const message = page.getByText("The Rust engine could not start in this browser.");
  const alert = page.getByRole("alert").filter({ hasText: "The Rust engine could not start in this browser." });
  await expect(message).toBeVisible();
  await expect(message).toHaveCount(1);
  await expect(alert.getByRole("button", { name: "Use JAX" })).toBeVisible();
  await expect(alert.getByRole("button", { name: "Try again" })).toBeVisible();
  await expect(page.getByRole("radio", { name: "JAX" })).not.toBeChecked();

  await alert.getByRole("button", { name: "Use JAX" }).click();
  await expect(page.getByRole("radio", { name: "JAX" })).toBeChecked();
  await expect(page.getByRole("radio", { name: "JAX" })).toBeFocused();
  await studio.done();
  expect(await studio.results()).toEqual(before);
});

test("engine: Try again loads Rust after a temporary network fault", async ({ studio, page }) => {
  await studio.done();
  const before = await studio.results();
  await page.route(RUST_FILE, (route) => (/[?&]import/.test(route.request().url()) ? route.continue() : route.abort()));
  await page.getByRole("radio", { name: "Rust" }).click();
  await expect(page.getByText("The Rust engine could not start in this browser.")).toBeVisible();
  await page.unroute(RUST_FILE);
  const alert = page.getByRole("alert").filter({ hasText: "The Rust engine could not start in this browser." });
  await alert.getByRole("button", { name: "Try again" }).click();
  await studio.done();
  await studio.method("Borgonovo");
  await expect(page.getByText(/Rust computed this in/)).toBeVisible();
  expectSame(await studio.results(), before);
});

test("engine: a blocked Rust script shows one message and Try again recovers", async ({ studio, page }) => {
  await studio.done();
  const script = /rustKernels/;
  await page.route(script, (route) => route.abort());
  await page.getByRole("radio", { name: "Rust" }).click();

  const message = page.getByText("The Rust engine could not start in this browser.");
  const alert = page.getByRole("alert").filter({ hasText: "The Rust engine could not start in this browser." });
  await expect(message).toBeVisible();
  await expect(message).toHaveCount(1);
  await expect(alert.getByRole("button", { name: "Use JAX" })).toBeVisible();
  await expect(alert.getByRole("button", { name: "Try again" })).toBeVisible();
  await expect(page.getByText(/Failed to fetch dynamically imported module/)).toHaveCount(1);

  await page.unroute(script);
  await alert.getByRole("button", { name: "Try again" }).click();
  await studio.done();
  await studio.method("Borgonovo");
  await expect(page.getByText(/Rust computed this in/)).toBeVisible();
});

test("engine: a blocked JAX script shows one message and Try again recovers", async ({ page }) => {
  const script = /jaxKernels/;
  await page.route(script, (route) => route.abort());
  await page.goto("/");
  await page.getByRole("button", { name: "Load an example" }).click();
  await page.getByRole("menuitem", { name: /^Reactor/ }).click();

  const message = page.getByText("The engine could not start in this browser.");
  const alert = page.getByRole("alert").filter({ hasText: "The engine could not start in this browser." });
  await expect(message).toBeVisible();
  await expect(message).toHaveCount(1);
  await expect(alert).toContainText(/Failed to fetch dynamically imported module/);
  await expect(alert.getByRole("button", { name: "Use JAX" })).toHaveCount(0);

  await page.unroute(script);
  await alert.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Results are ready" })).toBeAttached({ timeout: 30_000 });
  await page.getByRole("button", { name: "Details of PAWN", exact: true }).click();
  await expect(page.getByText(/JAX computed this in/)).toBeVisible();
});

test("engine: without WebAssembly the default JAX engine shows the single message", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(globalThis, "WebAssembly", { value: undefined, configurable: true, writable: true });
  });
  await page.route(/analysis\.worker/, async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    await route.fulfill({ response, body: `Object.defineProperty(globalThis, "WebAssembly", { value: undefined, configurable: true, writable: true });\n${body}` });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Load an example" }).click();
  await page.getByRole("menuitem", { name: /^Reactor/ }).click();

  const message = page.getByText("This browser cannot run WebAssembly, so neither engine can compute.");
  await expect(message).toBeVisible();
  await expect(message).toHaveCount(1);
  await expect(page.getByRole("button", { name: "Use JAX" })).toHaveCount(0);
  await expect(page.getByText(/Backend not initialized: wasm/)).toHaveCount(1);
});

test("engine: a Rust start failure shows its message once beside methods that did start", async ({ studio, page }) => {
  await studio.done();
  let refused = false;
  await page.route(RUST_FILE, (route) => {
    if (/[?&]import/.test(route.request().url()) || refused) return route.continue();
    refused = true;

    return route.abort();
  });
  await page.getByRole("radio", { name: "Rust" }).click();
  const message = page.getByText("The Rust engine could not start in this browser.");
  await expect(message).toBeVisible();
  await expect.poll(() => studio.grid.getByRole("meter").count()).toBeGreaterThan(0);
  await expect(message).toHaveCount(1);
  const failed = studio.grid.getByText("the engine did not start");

  if ((await failed.count()) === 0) await page.getByRole("button", { name: /^Plot Purity/ }).click();
  await expect(failed.first()).toBeVisible();
});

test("engine: a start failure in the interval worker shows the message once and keeps the results", async ({ studio, page }) => {
  await studio.done();
  await page.getByRole("radio", { name: "Rust" }).click();
  await studio.done();
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  await page.getByLabel("Polynomial order").fill("6");
  await page.getByLabel("Resamples for the intervals").fill("10000");
  await studio.closePopover();
  await studio.done();
  await studio.method("PCE");
  await expect(studio.button("Compute the intervals")).toBeVisible();

  await page.route(RUST_FILE, (route) => (/[?&]import/.test(route.request().url()) ? route.continue() : route.abort()));
  await studio.button("Compute the intervals").click();
  const message = page.getByText("The Rust engine could not start in this browser.");
  await expect(message).toBeVisible();
  await expect(message).toHaveCount(1);
  await expect(page.getByText("the engine did not start")).toBeVisible();
});

test("engine: a Rust file that WebAssembly rejects with a CompileError shows the message, with the reason", async ({ studio, page }) => {
  await studio.done();
  const before = await studio.results();
  await page.route(RUST_FILE, (route) => (
    /[?&]import/.test(route.request().url())
      ? route.continue()
      : route.fulfill({ status: 200, contentType: "application/wasm", body: "not a wasm module" })
  ));
  await page.getByRole("radio", { name: "Rust" }).click();

  const message = page.getByText("The Rust engine could not start in this browser.");
  await expect(message).toBeVisible();
  await expect(message).toHaveCount(1);
  await expect(page.getByRole("alert")).toContainText(/CompileError|expected magic word/);

  await studio.button("Use JAX").click();
  await studio.done();
  expect(await studio.results()).toEqual(before);
});

test("engine: Rust is called experimental, and its licences are there to read", async ({ studio, page }) => {
  const note = page.getByText("The Rust engine is experimental.");
  await expect(note).toHaveCount(0);
  await page.getByRole("radio", { name: "Rust" }).click();
  await expect(note).toBeVisible();

  for (const [name, text] of [["Rust: Notice", "The Rust standard library"], ["Rust: Licence", "Permission is hereby granted"], ["Rust: MIT", "Permission is hereby granted"], ["Rust: Apache 2.0", "Apache License"], ["Rust: Third-party notices", "Copyright"]]) {
    const href = await page.getByRole("link", { name, exact: true }).getAttribute("href");
    const answer = await page.request.get(new URL(href ?? "", page.url()).href);
    expect(answer.headers()["content-type"]).toContain(href?.endsWith(".html") ? "text/html" : "text/plain");
    expect(await answer.text()).toContain(text);
  }

  await studio.done();
  studio.expectClean();
});
