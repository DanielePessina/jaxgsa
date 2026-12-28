# How jaxgsa studio works

jaxgsa studio is one page: the user's table on the left, the results on the right. It starts without a table. There are three ways to get one.

- **Open your file.** One table holds the inputs and the results. The user can also drop a file on the page or paste a table.
- **Load an example.** The table comes with its outputs, so the results appear at once. The reactor is an ordinary table. The others fill a Sobol design. For the benchmark functions, the page also shows the exact indices.
- **Generate a sampling design.** For a model that runs elsewhere. It is a random sample, or the design of Sobol, Kucherenko, eFAST or Morris. The form starts on the random sample. A saved form keeps its own choice. The user downloads the runs, fills in the results and brings the table back.

The table on the left groups its columns into inputs, outputs and ignored columns. A click on the name of a group folds it into one narrow column. A folded group still marks the rows with a value that cannot be used.

The results open with a grid (`EffectGrid.tsx`): inputs as rows, methods as columns, and in each cell the bar, the 95% interval, the value and the rank. Under it, `DataPlot.tsx` draws the rows of the table: the chosen input against the output. A number is the estimate with its 95% interval: 0.532 ± 0.003. When the two distances differ, both stand beside the estimate, one above the other. When the estimate lies outside its interval, the two ends stand in brackets, or one above the other when the line would be too long. Very small and very large numbers are powers of ten (`numberText.ts`). A tooltip gives the two ends of the interval. The exported files hold plain numbers, with the ends in their own columns.

"About these results" under the plot holds the notes: how to read the columns, and which rows are used. Its line always counts the rows that are left out.

The table header, the grid and the plot share one chosen input. A click on a method name opens the page of that method, with all its indices, the fit and the notes.

- A bar compares the inputs within one column. Each column has its own scale.
- The bar of optimal transport has two parts: solid for the shift of the mean (`advective`), hatched for the change of the spread or the shape (`diffusive`). Its interval is that of the whole bar. A dotted line marks the noise floor: the index of one extra input with random values. `TransportKey.tsx` holds these marks, and the line under the grid and the page of the method explain them.
- Beside the R2 of HSIC stands the p-value of its test, such as p = 0.35, where the other methods have their interval.
- With more than 5 columns, the grid scrolls sideways. The names of the inputs stay in view, and every column has at least 144 px.
- With more than 6 inputs, a row is one line high and the grid scrolls by itself, so the plot stays on the screen. The exported image holds all rows.
- The rows and the plot stay in place while results and intervals arrive. Every row has a fixed height, and every changing line has its place from the start.
- The first complete results sort the rows once (`keepOrder` in `ranking.ts`). An order that the user chose stays, also for another engine or output.
- With up to 6 inputs, each input has its own colour. Otherwise only the chosen input has one (`inputLook.ts`).
- The plot draws at most 5,000 points and says so. The lines use every row (`scatter.ts`).
- With optimal transport, a switch above the plot chooses what lies over the dots. "Median" is the median in 8 slices. "Shift and spread" is the mean and the middle 80% in each slice, against those of all rows. It has 8 to 25 slices, with at least 40 rows in each when there are more than 8.

## Where the code is

| Folder | Holds |
| --- | --- |
| `src/tables/` | Files to columns and numbers, checks, run matching, exports. No React. |
| `src/studio/` | The page, its state (`useStudy.ts`), what runs (`plan.ts`, `useAnalyses.ts`), and the engine interface (`engineApi.ts`). |
| `src/components/ui/` | Generated shadcn/ui components. Lint skips them. |
| `src/site/engine.ts` | Sampling designs, and results from the numbers of an engine. The page does not import it. |
| `src/site/kernels.ts` | What an engine must compute. `jaxKernels.ts` and `rustKernels.ts` do it. |
| `src/site/model.ts` | Plain types that the page and the engine share. |
| `src/jaxgsa/` | The method ports, checked against `../goldens` and the shared Python problems. |

## Rules

- No data leaves the browser. There is no server.
- The page never computes. Every calculation gets its own worker (`studio/workerEngine.ts`), which ends with the calculation. Stop ends it at once.
- An uploaded file is hostile: it opens in a worker, with limits on size, rows, columns and time (`tables/cells.ts`). Formulas never run. Text that looks like a formula is made harmless in exports.
- Nothing is dropped or changed without a word. Every guess shows on the page. Rows are left out only when the user agrees.
- Input ranges are a guess until the user confirms them.
- The page says what each method measures and needs. It does not say which one to pick.
- Colours come from the theme variables in `src/index.css`.

## What runs by itself

There is no Run button. The studio runs every method that fits the table and that the user did not turn off. `whyNot` in `plan.ts` decides what fits, and gives one short reason for each method it leaves out. A method must be correct for the table, not only possible:

- The method of a sampling design (Sobol, Kucherenko, eFAST, Morris) needs every run.
- PCE, Shapley, HDMR, VKOGA, rank, Borgonovo, PAWN, optimal transport and HSIC accept any random sample. In a Sobol table they use the A and B rows only. In a Kucherenko table they use the first block only. They never use Morris or eFAST rows, because those rows follow paths.
- PCE and Shapley need independent inputs, and no normal input with limits.
- Borgonovo, PAWN and optimal transport need at least 100 rows. PAWN also needs enough rows in enough slices of each input. Borgonovo needs a continuous output.
- HDMR needs at least 26 rows (6 with one input), and inputs that are not constant and do not follow exactly from others. It accepts inputs that move together, and normal inputs with limits. The Rust engine also needs 25 rows for each pair of inputs, as `engine="rust"` in Python: 375 rows for 6 inputs, 2,625 for 15 (`pairRows` in `engines.ts`). JAX then still takes the table. HDMR is left out when one fit is expected to take more than 10 minutes, or more than 2 GB of memory (`MAX_BYTES`).
- VKOGA needs at least 10 rows and 2 independent inputs, and inputs that are not constant and do not follow exactly from others. It accepts normal inputs with limits. The Python package also handles dependent inputs. VKOGA is left out when it is expected to take more than 10 minutes.
- Rank needs at least 3 rows. It accepts inputs that depend on each other, and outputs with few different values.
- HSIC needs at least 4 rows. It accepts inputs that depend on each other, and outputs with few different values. It compares all pairs of rows, and is left out when that is expected to take more than 10 minutes (`MAX_SECONDS` in `engines.ts`). With 6 inputs, this is about 65,000 rows with JAX and 115,000 rows with Rust.
- PCE, Shapley, HDMR, VKOGA, rank and HSIC are left out for an output with the same value in every row.

`useAnalyses.ts` runs up to three workers at once. The output on screen goes first. An edit stops the old work and starts again after 250 ms. PCE and Shapley share one fit. Rust fits all outputs of a table at once. HDMR does so with both engines.

A method that is expected to need more than 5 s for one output waits for a click. If all outputs together need more than 60 s, only the output on screen starts by itself.

Time of HSIC with its 200 permutations, for one output on an Apple M1 Pro:

| Engine | 400 rows, 6 inputs | 2,000 rows, 6 inputs | 2,000 rows, 15 inputs | 8,000 rows, 6 inputs |
| --- | ---: | ---: | ---: | ---: |
| JAX | 0.2 s | 1.6 s | 3.2 s | 12 s |
| Rust | 0.06 s | 0.3 s | 0.6 s | 3.1 s |

An output with extreme outliers takes longer than the estimate: 6.5 s with JAX and 16 s with Rust for 2,000 rows and 6 inputs. The page then says that it is late, and Stop ends it.

Time of HDMR for one output on the same computer. The intervals have 1,000 resamples, and each one is a new fit:

| Engine | Work | 400 rows, 6 inputs | 2,000 rows, 6 inputs | 8,000 rows, 6 inputs | 4,000 rows, 15 inputs |
| --- | --- | ---: | ---: | ---: | ---: |
| JAX | fit | 0.03 s | 0.08 s | 0.3 s | 6.2 s |
| JAX | intervals | 21 s | 57 s | 3 min | 1 h 37 min |
| Rust | fit | 0.01 s | 0.02 s | 0.08 s | 1.3 s |
| Rust | intervals | 2.7 s | 10 s | 41 s | 16 min |

Time of VKOGA for one output on the same computer. The intervals have 1,000 resamples, and each one is a new fit:

| Engine | Work | 400 rows, 6 inputs | 400 rows, 15 inputs | 2,000 rows, 6 inputs | 2,000 rows, 15 inputs |
| --- | --- | ---: | ---: | ---: | ---: |
| JAX | fit | 4.3 s | 4.8 s | 13 s | 13 s |
| JAX | intervals | 1.5 min | about 4 min* | 3.5 min | about 6 min* |
| Rust | fit | 2.8 s | 3.3 s | 5.9 s | 5.8 s |
| Rust | intervals | 1.2 min | about 3 min* | 2 min | about 4 min* |

\* The estimate that the page shows, not measured.

Time from opening a CSV file to all automatic results of PCE, Shapley, Borgonovo and PAWN. These times are from before optimal transport was added. The computer is an Apple M1 Pro with headless Chromium 153 and the production build. Each time is the median of three runs, each in a new browser context. Two other programs used one processor core each during the runs.

| Engine | Rows | 4 inputs, 1 output | 4 inputs, 20 outputs | 15 inputs, 1 output | 15 inputs, 20 outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| JAX | 400 | 0.4 s | 1.0 s | 0.4 s | 1.2 s |
| JAX | 2,000 | 0.4 s | 1.2 s | 2.9 s | 19 s |
| JAX | 10,000 | 0.6 s | 2.2 s | 0.9 s* | 2.6 s* |
| Rust | 400 | 0.3 s | 0.6 s | 0.4 s | 0.7 s |
| Rust | 2,000 | 0.4 s | 0.7 s | 0.8 s | 1.0 s |
| Rust | 10,000 | 0.5 s | 1.3 s | 2.2 s | 2.8 s |

\* PCE and Shapley wait for a click. The estimate is 15 s per output.

## Which methods are on

`MethodBox.tsx` stands above the grid. It is one line that counts the methods. Opened, it shows the methods in four groups: share of variation, change of distribution, size of change, dependence. A click turns a method on or off. Methods that cannot use the table are grey, and one line per reason stands below them. The reasons come from `whyNot`.

The browser keeps the names of the methods and "on" or "off" (`methods` in `session.ts`). A method that is not in the list starts on, except the ones in `START_OFF` (`methodFacts.ts`): HDMR, VKOGA, rank and HSIC. The grid, the order of the rows, "Results are ready" and the exported files hold only the methods that are on.

- Turning a method off ends its worker, or takes it out of the queue. The same holds for its intervals. On again, unfinished work starts from the beginning.
- Finished results and intervals stay, also those of single outputs. On again shows them without a new calculation. `useCleanup` in `useAnalyses.ts` removes them when the table, the ranges or the settings change.
- PCE and Shapley share one task. It runs while at least one of them is on.

This rests on TanStack Query: a query that no component uses any more is cancelled, and its late answer is dropped. `e2e/methods.spec.ts` counts the workers.

## How the rows were sampled

The line "Rows:" in the table header always says how the studio takes the rows (`RowSampling.tsx`). `useSampling.ts` decides it.

- **A design made here.** `runs.xlsx` holds its settings, and a CSV with `run_id` is matched to the last design of this browser.
- **Random sample.** Every other table counts as one: Monte Carlo, Latin hypercube, Sobol sequence, past runs.
- **Sobol (Saltelli) design, made elsewhere.** The studio reads it from the rows. Sobol runs on it.
- **eFAST design, made elsewhere.** The studio reads it from the rows. eFAST runs on it, and no other method can.
- **Another design for one method, made elsewhere.** Morris, Kucherenko or others. No method runs, because the rows are not a random sample and the studio does not know their order.

The user can change between the last four. The choice never skips the check of a Sobol or eFAST design.

### Reading a Sobol design

`tables/sobolDesign.ts` reads the design from the input values. A wrong yes gives wrong indices without a word, so both checks must pass:

1. Every mixed row is A with one value from B, or B with one value from A. Every cell is compared. Rounding does no harm, because equal values stay equal.
2. For each input, the values in A and B are unrelated and have the same average, within 4 standard errors. Repeated runs, some grids and studies around one point pass the first check, and fail here.

The layouts:

- One base point after the other: A, AB, B or A, AB, BA, B (jaxgsa and SALib), and A, B, AB or A, B, BA or A, B, AB, BA.
- The same parts in blocks: all rows of A, then the next part.

What the studio does with it:

- The reader gives the same design object as a design made here, with a map from design runs to table rows. The kernels do not change.
- The BA rows of a second-order design are not used. S1 and ST come from A, AB and B. Python centres the outputs on all rows, so its S1 for the same table can differ a little: at most 0.003 with 16 base points and 0.00003 with 64 in our tests. ST is the same.
- The other methods use the A and B rows, as for a design made here.
- Sobol needs a result for every row. When some are missing, the other methods can still use the rest of A and B.
- Sobol does not use the ranges or distributions on the page. The indices belong to the distributions from which the rows were drawn, normal or uniform.
- Sobol assumes independent inputs. A note names inputs that move together in A and B. With 256 or more such rows, a strong link (correlation 0.3 or more) leaves Sobol out. A shorter Sobol sequence can show such a link by chance.

The studio does not read:

- a design with one input, or with fewer than 16 base points. With 16 base points and many inputs, the second check can also refuse a good design;
- a design that was sorted or shuffled, or that lost rows. The Python package stores a repeated run once, so an unscrambled or categorical design has lost rows;
- a design for groups of inputs.

When the check fails, `whyNoSobolDesign` gives one reason. It names two rows that must be equal and are not, by their place in the file.

### Reading an eFAST design

`tables/efastDesign.ts` reads it. In an eFAST design, every input goes up and down along a triangle wave. There is one curve for each input, and in its own curve an input has the fastest wave. The number of rows, the number of inputs and M fix how many times each input goes up and down.

- The strongest wave of the first input shows M.
- Then the wave that fits best is found for every input in every curve. Every value must lie on its wave, within 1% of the height. Values with 4 digits pass. With 3 digits, inputs whose range is small next to their size can fail.
- The start of each wave is free, so the seed is not needed. The ranges are not needed either.
- A normal input follows the wave only as a share of its distribution. So the user sets "Normal" in the header of the column. The mean and variance that the studio suggests from the column are close enough.

The studio does not read a design with one input, one that was sorted or lost rows, or a short curve in which SALib gives two inputs the same wave. An eFAST design that fails has no pattern that `findStepPattern` can see. It counts as a random sample until the user names it. `whyNoEfastDesign` then names the wrong value when there is only one, or the curve and the input that do not fit.

### Other designs

`findStepPattern` in `tables/study.ts` finds other designs. It counts the rows in which only one input differs from the row above, or from the first row of their group. When there are more such rows than chance gives, the studio starts with "another design". Morris designs and incomplete Sobol designs look like this. Random samples, Latin hypercubes, whole-number tables and factorial grids are not flagged (`stepPattern.spec.ts`). The pattern does not find Kucherenko designs, eFAST designs with wrong values, an incomplete Sobol design in blocks, or a design that was sorted again. A Morris design with 2 inputs looks like a small grid, so it is not flagged either. For these the user sets the line. A table with `run_id` that counts as a random sample gives a note.

`sobolDesign.spec.ts` and `efastDesign.spec.ts` hold the tables that must be read and those that must not. `scripts/design_tables.py` writes real tables of jaxgsa and SALib with the indices of Python. CI does not run it, because it needs SALib.

A random sample made here may have missing runs, because the rest is still a random sample.

## The PCE fit

The fit follows the float64 rule of the Python package (`src/jaxgsa/pce/leastSquares.ts`). It uses a QR factorisation, and the ridge follows from the design. A fixed ridge gave wrong indices when the values filled a small part of the input ranges. The shared problems pin that case (`range-order-3` and `range-order-5` in `src/site/shared-problems.golden.json`).

PCE and Shapley are left out when an input is a linear combination of others. They are also left out for an output with the same value in every row. The page warns when the design is near singular, and when the indices depend on the ridge.

## VKOGA

Each engine has its own search and fit: `engines/rust/src/vkoga.rs`, and `src/jaxgsa/vkoga/fit.ts` for JAX. The rest is in `engines/rust/web/src/kernelSurrogate.ts`, and both engines use it. The grids, the 10 folds, the 300 bumps and the stopping rules are those of `vkoga.analyze`.

Three things differ from Python:

- **S1 and ST.** Python samples both. The studio takes only independent inputs, so every integral of a bump is a product of integrals over one input, and S1, ST and the variance have no sampling error. There are two ways to add up the bumps. The first adds up all pairs of bumps. It loses digits when the bumps are much higher than the surface: with 2,000 rows of the Ishigami function, their heights reached 2e8, and rounding gave a variance of -84. Then the second way writes the surface in Legendre polynomials and adds up squares. Such bumps are wide, so 20,000 products of polynomials are enough. On 33 surfaces with 2 to 30 inputs, S1 and ST were within 1e-6 of a dense integration.
- **Folds.** The rows go to the folds by the golden ratio, not by a random order. The shared problems use the same folds in Python. The error on held-out rows then agrees to 1e-6, and to 0.5% in the hardest case.
- **Outputs.** Every output has its own fit. Python fits all outputs of one call with the same bumps, width and ridge.

The intervals always wait for a click (`INTERVALS_ON_CLICK` in `methodFacts.ts`). A resample keeps the width and the ridge of the estimate, as in Python.

## Help and walkthrough

`HelpPane.tsx` shows one topic at a time over the page. The words are in `helpText.ts`. They state what each method does, and do not recommend one. The "?" beside a method opens its topic. "Help" and "Show me around" stand in the header, with and without a table.

`tour.ts` holds the walkthrough. It uses driver.js (MIT), which loads only when the walkthrough starts. Each stop points at an element with a `data-tour` attribute. A stop without its element is left out. Without a table, the walkthrough loads the first example. It never replaces a table.

## Examples

`examples.ts` holds the inputs, the outputs and the model of each example. `exampleModels.ts` holds the environmental model and Campbell2D. `examples.spec.ts` compares both with a Python version.

The "i" beside the name of a loaded example opens `ExamplePane.tsx`. It gives the equation, the inputs, the outputs, the exact Sobol indices where they are known, and the reference. The words are in `exampleText.ts`. The panel covers the table only, so the results stay in use.

The equations are LaTeX files in `src/studio/equations/`. The build turns them into MathML with Temml (MIT, `vite.config.ts`), so the page loads no maths library. A formula with a mistake stops the build. Chrome, Firefox and Safari draw MathML themselves.

## Intervals

Every method except eFAST and HSIC gets a 95% bootstrap interval for each index. eFAST has one search curve per input, so there is nothing to resample. HSIC has a permutation test in place of an interval, as in Python: a repeated row would raise the index. The grid shows its p-value beside the number. The rules are those of the Python package: the unit that is resampled, the percentile rule, and what happens to a draw that gives no number. `src/jaxgsa/bootstrap.ts` holds the common part. Each method has its own `bootstrap.ts`.

A resample of HDMR is a new fit of all curves and surfaces. Resampling raises the indices, so the draws are shifted until their mean is the estimate, as in Python.

Rank does not draw rows with repeats, because a repeated row would pair with itself. Each resample has 80% of the rows, all different, and the spread is scaled up to the size of the table. The interval also covers the estimate without its bias, as in Python.

The random draws differ from those of Python, and between the engines. So the tests compare the intervals with a tolerance that is a share of their width. `web/scripts/shared_problems.py` makes the Python numbers and stores them in `src/site/shared-problems.golden.json`.

The intervals never hold up the results. They start when the results that start by themselves are there, and the output on screen goes first. The same limits apply: more than 5 s for one output waits for a click (VKOGA always does), and more than 60 s for all outputs together computes only the output on screen. `expectedIntervalSeconds` in `useAnalyses.ts` makes the estimate. The number of resamples is a setting (1,000 at the start, 100 to 10,000). The studio never lowers it by itself.

Every PCE resample chooses its ridge from its own rows, as in Python. The page and the About sheet count the resamples with a near singular design, and those whose indices depend on the ridge. These resamples stay in the interval.

In the files, `low` and `high` stay empty for an interval that is not computed. The About sheet says for how many outputs they are there. For VKOGA it also gives the width of the bumps (`gamma`) and the smoothing (`ridge`) of each output.

## Several outputs together in optimal transport

The page of optimal transport has a second table (`JointTable.tsx`). It compares the output on screen at one time with all times of that output (`mode="trajectory"` in Python) and with all outputs (`mode="multivariate"`). A column is there only when the table has several times or several outputs. The first column is the result of the page itself.

There is no closed form for these modes. Every class of every input needs an entropic solver, 25 per input. So nothing here starts by itself (`useJoint.ts`): one click computes the indices, and a second click the intervals. Both can be stopped. A solve that does not reach the tolerance is reported under the table.

Every resample costs as much as the indices, so the intervals use 200 resamples and not the number in the settings. The page says so. On the spill model with 400 rows, the ends of the `ot` intervals from 200 resamples were within 0.006 of those from 1,000 (four seeds). The time is that of the chosen engine. Work that is expected to take more than 10 minutes is not offered, and the page says why.

Time of 200 resamples for 4 inputs on an Apple M1 Pro. The number of outputs hardly changes it.

| Engine | Rows | Expected | Measured |
| --- | ---: | ---: | ---: |
| Rust | 400 | 7 s | 6.7 s |
| Rust | 1,000 | 45 s | 49 s |
| JAX | 400 | 35 s | 35 s |

With 4 inputs, the limit of 10 minutes is at about 3,250 rows with Rust and 1,450 rows with JAX. The exported files do not hold these numbers.

## Shared test problems

`web/scripts/shared_problems.py` writes `src/site/shared-problems.golden.json`. It holds small problems with their marginals, inputs and outputs, and what `jaxgsa` returns with `engine="jax"` in float64 for the thirteen studio methods: Sobol, eFAST, Morris, Kucherenko, Borgonovo, PAWN, optimal transport, rank, HSIC, PCE, Shapley, HDMR and VKOGA. The cases cover an ordinary problem, several outputs, non-uniform marginals, small N, repeated rows, whole-number inputs on class edges, constant outputs and outputs that differ in a few rows, equal Sobol A/B runs and a constant Kucherenko joint block, large means, output scales and one very large row. The file also holds the Python bootstrap intervals and the PCE range case.

`src/site/sharedProblems.spec.ts` runs every case and interval through the common `Kernels` interface for each engine in `ENGINES`. An outcome is a value, a missing value (`"NaN"` in the file) or an error, and the studio must agree on which one it is. Point values compare with 1e-9 relative; a case that needs a looser tolerance stores `rtol` and the reason. HDMR compares with 1e-7, because each solve rounds in its own way. The p-values of HSIC compare within what 200 random orders allow. Interval endpoints compare within `share` of the interval width, because the random draws differ between the languages.

To add a case, add its input and output in `build()` in the Python script, call `add_case`, regenerate the file, and run `npm test` in `web/`. Adding an engine needs one line in `ENGINES` in `sharedProblems.spec.ts`.

Regenerate with `uv run python web/scripts/shared_problems.py`. CI runs the same script with `--check`; it compares the fresh answers with the committed file using a tolerance and fails when the file is out of date. A change in `src/jaxgsa` that moves a number therefore forces a new file, and the new file makes the studio test fail until the studio follows.

## Engines

The user switches between JAX and Rust in the header. JAX is the default. The Rust kernels come from `engines/rust/web`, and load only when Rust is first used. The build also holds the licence texts of the Rust module (`vite.config.ts`), and the footer links them when Rust is on. The footer says that this engine is experimental. Both engines give the same numbers. `e2e/engine.spec.ts` checks this for every method. The sampling designs do not depend on the engine.

If an engine module cannot load, the results pane shows one short message with the technical reason, and when WebAssembly is available it offers `Use JAX` and `Try again`; the table and existing results stay. When WebAssembly itself is missing, the message says that neither engine can compute.

The accents follow the engine through `data-engine` on the root element (`src/index.css`): green with JAX, bronze with Rust. All other colours stay the same. Every problem also has an icon or text.

`engines.ts` lists the engines and the methods each one has. The page passes one engine key to `useStudy`. The key goes with every calculation, and it is part of the query key, so a change of engine computes again. A method that the engine does not have is left out with a reason. It never moves to another engine. The page and the exports name the engine and the calculation time. That time leaves out the start of the worker.

## Names in a table

- `run_id` matches the rows of a returned sampling design, or of a random sample made here. Names compare without case and extra spaces. A name that lost its punctuation in R or MATLAB still matches when only one fits.
- `level_t10` is the output `level` at time 10. Any finite number can follow `_t`.
- `runs.xlsx` holds the study settings on its second sheet, so the file reopens the study in any browser.
