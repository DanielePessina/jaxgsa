/** The empty page: one question, two answers. */

import { Button } from "@/components/ui/button";
import { AddTable } from "./AddTable";
import { METHOD_FACTS } from "./methodFacts";
import { ErrorNote } from "./Problems";
import { plural } from "./ui";
import type { Study } from "./useStudy";

export function StartScreen({ study }: { study: Study }) {
  const saved = study.savedRecipe;

  return (
    <div className="mx-auto max-w-5xl space-y-8 py-10">
      <div className="space-y-3">
        <h1 tabIndex={-1} className="text-3xl font-medium tracking-tight outline-none sm:text-4xl">
          Find which inputs move your result.
        </h1>
        <p className="max-w-2xl text-base text-muted-foreground">
          Bring a table with one row per run of your model or experiment. The studio ranks the inputs by how much they
          change the output. Your table stays in this browser.
        </p>
      </div>
      <ErrorNote study={study} />
      <div className="grid items-stretch gap-6 md:grid-cols-2">
        <section aria-labelledby="have-data" className="flex flex-col gap-3">
          <h2 id="have-data" className="text-xl font-medium">I already have data</h2>
          <p className="text-sm text-muted-foreground">One table that holds the inputs and the results.</p>
          <AddTable big study={study} title="Drop your table here" />
          <div>
            <Button type="button" variant="link" className="px-0" onClick={study.openExampleTable}>
              Open an example table
            </Button>
          </div>
        </section>
        <section aria-labelledby="have-model" className="flex flex-col gap-3">
          <h2 id="have-model" className="text-xl font-medium">I have a model to run elsewhere</h2>
          <p className="text-sm text-muted-foreground">The studio makes a table of runs. You fill in the results and bring it back.</p>
          <div className="flex grow flex-col justify-center rounded-xl border border-border bg-card px-6 py-8">
            <ol className="list-decimal space-y-2 pl-5 text-sm">
              <li>Name your inputs and give each one a range.</li>
              <li>Download the run table as Excel or CSV.</li>
              <li>Run your model once per row and write down the result.</li>
              <li>Drop the filled-in table here.</li>
            </ol>
            <div className="mt-6 flex flex-wrap gap-2">
              <Button type="button" size="lg" onClick={() => study.goTo("runs")}>Describe my inputs</Button>
              {saved && (
                <Button type="button" size="lg" variant="outline" disabled={study.making} onClick={study.continueSaved}>
                  {study.making
                    ? "Opening…"
                    : `Continue the ${METHOD_FACTS[saved.method].title} study (${plural(saved.problem.names.length, "input")})`}
                </Button>
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
