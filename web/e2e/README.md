# jaxgsa studio end-to-end tests

Playwright tests that drive the real app in headless Chromium.

## Run

```sh
cd web
npm ci
npm run test:e2e
```

The first run builds the app into `e2e/.build` (served at `/`) and starts `vite preview`.
The tests see the production bundle.
The tests always build and serve their own copy, on port 4187.

| Variable | Effect |
| --- | --- |
| `E2E_BASE_URL` | Test a server that already runs (for example `npm run dev`). No build. |
| `E2E_CHANNEL` | Browser channel. Default: `chrome` (installed Google Chrome) locally, `chromium` in CI. |
| `CI` | Two workers, one retry, HTML report. |

Without Google Chrome, install the Playwright browser once:

```sh
npx playwright install --with-deps chromium
E2E_CHANNEL=chromium npm run test:e2e
```

Run one file: `npm run test:e2e -- sampling-design.spec`. Debug: add `--headed` or `--debug`.

## Files

| File | Covers |
| --- | --- |
| `own-data.spec.ts` | "Open your file": messy files, problems, ranges, roles, and the same numbers as Python |
| `help.spec.ts` | The help and the walkthrough |
| `start.spec.ts` | The page without a table, and the examples |
| `sampling-design.spec.ts` | "Generate a sampling design": the random sample and all four designs, returned tables, changed and missing runs |
| `methods.spec.ts` | The methods on and off: workers that end, results that stay, one fit for PCE and Shapley, the saved choice, the reasons. How the rows were sampled |
| `page.spec.ts` | Example, saved settings, keyboard, accessibility checks in both themes, narrow windows, one method opened from the grid |
| `more-methods.spec.ts` | The methods that start off: turned on, their numbers with both engines, the exported files |
| `worker.spec.ts` | Slow methods and Stop, a crash, an edit during a calculation |
| `engine.spec.ts` | The switch between JAX and Rust: equal numbers for every method, colours |
| `intervals.spec.ts` | The 95% intervals: both engines agree, files, resamples setting, slow ones start on a click and stop |
| `steady.spec.ts` | The rows and the plot stay in place while results and intervals arrive |
| `failures.spec.ts` | One output or one calculation that fails or hangs leaves the others alone |
| `helpers.ts` | `Studio` page object, tables, Ishigami |
| `fixtures/campaign.xlsx` | A workbook written by openpyxl, not by the studio |

## Rules

- Prefer role and text locators over CSS. The panels change often.
- Do not weaken an assertion to make a test pass. A failing test is a bug report.
- Generate files in memory (`setInputFiles` with a buffer). The one fixture is a workbook that other software made.
