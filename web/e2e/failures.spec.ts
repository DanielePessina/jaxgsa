/** One calculation that fails or hangs must not take the others with it. */

import type { Page } from "@playwright/test";
import { expect, test } from "./helpers";

type Trouble = "fails" | "hangs" | "loses Purity (%)";

/** Workers that compute the results of `method` get into trouble. All other work is untouched. */
async function sabotage(page: Page, method: string, trouble: Trouble): Promise<void> {
  await page.addInitScript(
    ([bad, what]) => {
      const Real = window.Worker;

      window.Worker = class extends Real {
        override postMessage(message: { kind: string; job?: { methods: string[]; y: { columns: { output: string; values: Float64Array }[] } } }) {
          if (message.kind !== "run" || !message.job?.methods.includes(bad)) super.postMessage(message);
          else if (what === "fails") setTimeout(() => this.dispatchEvent(new MessageEvent("message", { data: { kind: "failed", message: "no memory" } })));
          else if (what !== "hangs") {
            const columns = message.job.y.columns.map((c) => (c.output === "Purity (%)" ? { ...c, values: c.values.slice(1) } : c));
            super.postMessage({ ...message, job: { ...message.job, y: { ...message.job.y, columns } } });
          }
        }
      };
    },
    [method, trouble],
  );

  await page.reload();
}

const intervals = (page: Page) => page.getByText("95% intervals (1,000 resamples").filter({ visible: true });

test("failures: one method fails, and the others finish with their intervals", async ({ studio, page }) => {
  await sabotage(page, "borgonovo", "fails");
  await studio.done();
  await expect(studio.grid).toContainText("no memory");
  await expect(studio.grid.getByRole("button", { name: "Try again" })).toBeVisible();
  await studio.method("Borgonovo");
  await expect(studio.alerts).toContainText("no memory");

  for (const name of ["PCE", "Shapley", "PAWN"]) {
    await studio.method(name);
    await expect(intervals(page)).toBeVisible({ timeout: 30_000 });
  }
});

for (const engine of ["JAX", "Blood"]) {
  test(`failures: ${engine}: one output fails, and the other keeps its result and intervals`, async ({ studio, page }) => {
    await sabotage(page, "pce", "loses Purity (%)");
    await page.getByRole("radio", { name: engine }).click();
    await studio.done();
    await studio.method("PCE");
    await expect(page.getByText(/1 output has no result: Purity/)).toBeVisible();
    await expect(intervals(page)).toBeVisible({ timeout: 30_000 });
    await studio.choose("Output", "Purity (%)");
    await expect(studio.alerts).toContainText("PCE has no result for Purity (%)");
    await studio.method("PAWN");
    await expect(intervals(page)).toBeVisible({ timeout: 30_000 });
  });
}

test("failures: a method that hangs can be stopped, and holds nothing up", async ({ studio, page }) => {
  await sabotage(page, "pawn", "hangs");
  await studio.method("PAWN");
  await expect(studio.button("Stop PAWN")).toBeVisible();
  await studio.button("Stop PAWN").click();
  await expect(page.getByText("PAWN is stopped")).toBeVisible();
  await expect(studio.button("Compute PAWN")).toBeVisible();
  await studio.done();
  await studio.method("PCE");
  await expect(intervals(page)).toBeVisible({ timeout: 30_000 });
});

test("failures: a method that hangs says that it is late, and the intervals of the others go on", async ({ studio, page }) => {
  await sabotage(page, "pawn", "hangs");
  await studio.method("PAWN");
  await expect(page.getByText("Computing PAWN. It takes longer than expected.")).toBeVisible({ timeout: 40_000 });
  await studio.method("PCE");
  await expect(intervals(page)).toBeVisible({ timeout: 30_000 });
});
