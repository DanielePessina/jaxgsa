---
name: jaxgsa-web
description: Use when working on jaxgsa studio, the browser app under web/: its one-page table-and-results flow, opening tables and pasted data, generating sampling designs, table interpretation and run matching, engine switches, file/export contracts, and tests. Covers where each piece lives, what formats are accepted, and the checks that pin behavior.
---

# jaxgsa-web

jaxgsa studio is the WASM/React browser app in `web/` (live at
https://danielepessina.github.io/jaxgsa/studio/; the old workbench URL is only
a redirect page at `web/redirect/workbench.html`). It computes in the browser
with float64 math and keeps all data on the page. The product name is
"jaxgsa studio".

## The one-page flow

The app is one page: the table on the left, the results on the right
(`web/src/App.tsx`). It starts without a table, with three ways to get one:

1. **Open your file** — a user's own table with inputs and results
   (Excel/CSV/TSV/Parquet). The user can also drop a file on the page or paste
   tabular text. `openFile` / `openText` in `web/src/studio/useStudy.ts` read
   it in a worker.
2. **Load an example** — only Reactor is an ordinary table with its outputs.
   All other examples fill a Sobol design (`loadExample` in
   `web/src/studio/useStudy.ts`, with `exampleRecipe` in
   `web/src/studio/examples.ts`). Exact Sobol indices appear beside the
   computed ones for benchmarks; "About this example" opens the example info.
3. **Generate a sampling design** — draws a random sample, or plans Sobol, Morris,
   Kucherenko or eFAST runs. The user downloads the runs (`runWorkbook` / `runTable` in
   `web/src/tables/exportTable.ts`), runs the model once per row, fills the
   output column(s), and opens or drops the file back. `run_id` links rows to
   the design.

There is no Run button and no separate Analysis stage. Loading a table starts
every method that fits and is on automatically (`web/src/studio/useStudy.ts`,
`web/src/studio/useAnalyses.ts`, `web/src/studio/plan.ts`), sorting the rows
once. The Methods box above the grid (`web/src/studio/MethodBox.tsx`) turns
methods on and off. Methods that do not fit are grey there, with one short
reason each. Some methods start off (`START_OFF` in
`methodFacts.ts`). Turning a method off stops its work; finished results stay until
the table or its settings change. The line "Rows:" in the table header
(`web/src/studio/RowSampling.tsx`) says how the rows were sampled. A
complete Sobol (Saltelli) or eFAST design from elsewhere is read from its rows
(`web/src/tables/sobolDesign.ts`, `efastDesign.ts`), and its method runs on it.
For a table that looks like another design made elsewhere, no method runs until the user says that it
is a random sample. The grid shows every input in every method; a method name
opens its detail page, and the plot follows the chosen input/output. Help and
the walkthrough stay in the header. The engine radio group
(`web/src/studio/EngineSwitch.tsx`) switches between JAX and Rust; the choice
is saved and never switched silently. If an engine cannot start, the results
pane shows one short message with the technical reason, and offers "Use JAX"
and "Try again" when WebAssembly is available; results stay.

For the current file map, architecture, data flow and design notes, read
`web/docs/STUDIO.md`. Start code changes from `web/src/App.tsx`, the state in
`web/src/studio/useStudy.ts` and `web/src/studio/useAnalyses.ts`, table
reading and exports in `web/src/tables/`, and engine adapters in
`web/src/site/`. Workers live in `web/src/studio/workerEngine.ts` and
`web/src/studio/analysis.worker.ts`.

## Table rules and contracts

- **Opening files** (`web/src/tables/openFile.ts`,
  `web/src/tables/openTable.ts`): CSV, TSV and other delimited text; xlsx/xlsm
  workbooks; Parquet (parquet/pq). Format is sniffed from content first (`PK`
  workbook, `PAR1` Parquet, old OLE Excel refused; else text). Refused with a
  reason: old xls, pickled formats (pkl, joblib, npy, npz, json guidance,
  etc.), empty files and oversized files. Limits live in
  `web/src/tables/cells.ts`: 200 MB file, 50 MB workbook, 250 MB unzipped
  workbook, 5,000,000 cells, 1,048,576 rows, 5,000 columns. A file that takes
  more than 60 s is stopped. A second open cancels and supersedes the first
  (token + abort in `web/src/studio/useStudy.ts`), so an older read, error or
  header message never lands.
- **Reading a sheet** (`web/src/tables/interpret.ts`): guesses the header row,
  decimal mark (`point` or `comma`, warning if unclear), duplicate column
  names and column kinds; data rows are not dropped silently.
- **Roles and ranges** (`web/src/tables/interpret.ts`,
  `web/src/tables/study.ts`): every column is guessed as `input`, `output` or
  `ignore`; the user can change roles, decimal mark, header row and sheet, and
  set/round input ranges. Blank, text, date, ragged or summary rows are
  reported; rows are left out only after the user agrees. Validation requires
  at least one input and one output; chosen input and output columns must hold
  numbers. A constant input or output column stops the table and asks you to
  ignore it (for a returned study, constant output columns are checked too).
  Time-resolved output names use `_t<number>` (`classifyYColumn` /
  `yColumnLabel` in `web/src/site/model.ts`), e.g. `y_t0`, `y_t2.5`; a bare
  name is time 0. A literal `foo_t2` must be written `foo_t2_t0`.
- **`run_id` naming**: `run_id` is reserved for run numbers and matches
  case-insensitively with trimmed spaces (`matchName`). Tables from a returned
  study carry it; design-route tables without it are matched by input values,
  or by row order only after the user confirms. Missing runs can be left out
  with consent; changed inputs in a `run_id` table are refused.
- **Saved study** (`web/src/studio/useStudy.ts`, `web/src/studio/recipe.ts`,
  `web/src/site/session.ts`): localStorage keys are prefixed
  `jaxgsa-studio:v2:` (`engine`, `order`, `resamples`, `form`, `study`, `methods`,
  `methods-open`). The
  design form is validated with Zod (`studyForm` / `recipeOf`) and saved; a
  returned workbook carries the study recipe in its "Study settings (do not
  edit)" `About` cell, so the same file reopens the study. Uploaded data,
  designs and results are never stored.
- **Design rules** (`web/src/site/designForm.ts`): Sobol `baseN` is a power of
  2 and at least 16; eFAST points per curve must meet the minimum for the
  inputs; the form enforces the 5,000,000 cell cap and reports one message per
  field.
- **Exports** (`web/src/tables/exportTable.ts`): the design workbook has `Runs`
  (with blank output columns) and `About`; CSV design/result exports guard
  formula-like text and use BOM/CRLF for Excel. Results Excel has one sheet
  per method plus `About` (settings, engine, timing, intervals, warnings, fit)
  and a `Data` sheet when small enough. CSV results are tidy rows; image
  export uses `html-to-image`. Exports name the engine.
- **Intervals**: every method except eFAST and HSIC has 95% bootstrap intervals (rules
  in `web/src/jaxgsa/bootstrap.ts` and the per-method bootstrap files); they
  start after the automatic results and never hold them up. The resamples
  setting is 100 to 10,000 (default 1,000).
- **Borgonovo scaling**: delta and S1 are scale-free. The JAX port scales and
  centres the raw output with an exact power of two, and returns 0 when the raw
  variance is below the smallest normal float64, 2**-1022 (as Python does).
  `web/src/site/rustKernels.ts` passes raw outputs; the Rust engine itself
  scales large outputs first (`engines/rust/web/src/index.ts`). Expected
  values are checked against Python in the method specs.

## Tests and checks

- Unit tests (Vitest) live beside code under `web/src/`, including
  `web/src/tables/tables.spec.ts`, the `web/src/site/*.spec.ts` specs, the
  `web/src/studio/*.spec.ts` specs and the method ports under
  `web/src/jaxgsa/`. Run one file with `cd web && npx vitest run <path>`.
- End-to-end tests (Playwright) live in `web/e2e/`; read
  `web/e2e/README.md` and `web/e2e/playwright.config.ts`. The default run
  builds the production bundle and serves it on port 4187, or set
  `E2E_BASE_URL` to test an already-running server.
- Verification in `web/`: `npm ci`, `npm run lint` (oxlint), `npm run
  typecheck` (tsc), `npm test` (vitest), `npm run build`, and
  `npm run test:e2e`.
- CI: `.github/workflows/ci.yml` runs the `web` job (lint, typecheck, unit
  tests, production build, Playwright e2e); `.github/workflows/docs.yml`
  builds with `VITE_BASE=/jaxgsa/studio/`, copies the build into the Pages
  artifact under `studio`, and copies `web/redirect/workbench.html` under
  `workbench` as the redirect.
- Theme follows `prefers-color-scheme` with a localStorage override
  (`jaxgsa-theme`, see `web/src/site/ThemeToggle.tsx`, styles in
  `web/src/index.css`).

## Keep in mind

- Never change a table or drop a row silently; every guess and problem is shown
  in the UI and rows are left out only with user consent.
- Keep the page working while workers compute: all calculations run in workers
  and Stop cancels the current work.
- Tests use tolerant comparisons for floats (never exact equality) and exact
  checks only for integers, shapes, flags and labels. Do not weaken an
  assertion to make a change pass; a failing e2e test is a bug report.
- After UI wiring changes, smoke the one-page flow: open an example or file,
  wait for results, open a method, and switch engines.
