# How jaxgsa studio works

The page has one screen: the user's table, with the study beside it. There are two ways in.

- **I already have data.** One table holds the inputs and the results.
- **I have a model to run elsewhere.** The studio makes a run table. The user fills in the results and brings it back.

## Where the code is

| Folder | Holds |
| --- | --- |
| `src/tables/` | Files to columns and numbers, checks, run matching, exports. No React. |
| `src/studio/` | The screen, its state (`useStudy.ts`), and the engine interface (`engineApi.ts`). |
| `src/site/engine.ts` | The jax-js engine. The page does not import it. |
| `src/site/model.ts` | Plain types that the page and the engine share. |
| `src/jaxgsa/` | The method ports, checked against `../goldens`. |

## Rules

- No data leaves the browser. There is no server.
- The page never computes. Every calculation gets its own worker (`studio/workerEngine.ts`), which ends with the calculation. Stop ends it at once.
- An uploaded file is hostile: it opens in a worker, with limits on size, rows, columns and time (`tables/cells.ts`). Formulas never run. Text that looks like a formula is made harmless in exports.
- Nothing is dropped or changed without a word. Every guess shows on the page. Rows are left out only when the user agrees.
- Input ranges are a guess until the user confirms them.
- The page says what each method measures and needs. It does not say which one to pick.
- Colours come from the theme variables in `src/index.css`.

## Names in a table

- `run_id` matches the rows of a returned run table. Names compare without case and extra spaces. A name that lost its punctuation in R or MATLAB still matches when only one fits.
- `level_t10` is the output `level` at time 10. Any finite number can follow `_t`.
- `runs.xlsx` holds the study settings on its second sheet, so the file reopens the study in any browser.
