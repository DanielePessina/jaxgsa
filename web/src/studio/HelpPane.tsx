/** The help over the page: one topic at a time, with the least needed first. */

import { useEffect, useRef } from "react";
import { Route } from "lucide-react";
import { Button } from "@/components/ui/button";
import { DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import type { HelpTopic } from "./Help";
import { HelpDrawing } from "./HelpDrawing";
import { INTERVAL_HELP, METHOD_HELP, SHAP_HELP, START_HELP } from "./helpText";
import { DESIGN_METHODS, GIVEN_METHODS, isMethodKey, METHOD_FACTS, type MethodKey } from "./methodFacts";

const titleOf = (topic: HelpTopic) => (topic === "start" ? "About the methods" : topic === "intervals" ? "95% intervals" : METHOD_FACTS[topic].title);

const GROUPS: [string, HelpTopic[]][] = [
  ["General", ["start", "intervals"]],
  ["For your own rows", [...GIVEN_METHODS]],
  ["With a sampling design", [...DESIGN_METHODS]],
];

function Part({ title, children }: { title: string; children: string }) {
  return (
    <section>
      <h4 className="mb-1 font-medium">{title}</h4>
      <p>{children}</p>
    </section>
  );
}

function MethodTopic({ method }: { method: MethodKey }) {
  const help = METHOD_HELP[method];

  return (
    <>
      <p className="text-base font-medium">{help.question}</p>
      <HelpDrawing method={method} />
      <Part title="How it works">{help.how}</Part>
      <Part title={`How to read ${METHOD_FACTS[method].symbol}`}>{help.read}</Part>
      <details key={method} className="border-t pt-4">
        <summary className="w-fit cursor-pointer rounded-sm font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring">More</summary>
        <div className="flex flex-col gap-4 pt-4">
          <Part title="Data">{help.data}</Part>
          <Part title={method === "sobol" ? "Name" : "Next to Sobol indices"}>{help.sobol}</Part>
          {method === "shapley" && <Part title="Shapley effects and SHAP values">{SHAP_HELP}</Part>}
          <section>
            <h4 className="mb-1 font-medium">References</h4>
            <ul className="flex flex-col gap-1">
              {help.references.map((r) => <li key={r.text}><a className="text-link underline underline-offset-4" href={"doi" in r ? `https://doi.org/${r.doi}` : r.url} target="_blank" rel="noreferrer">{r.text}</a></li>)}
              <li><a className="text-link underline underline-offset-4" href={METHOD_FACTS[method].docs} target="_blank" rel="noreferrer">{METHOD_FACTS[method].title} in the package docs</a></li>
            </ul>
          </section>
        </div>
      </details>
    </>
  );
}

export default function HelpPane({ topic, onTopic, onTour }: { topic: HelpTopic; onTopic: (topic: HelpTopic) => void; onTour: () => void }) {
  const text = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Without the braces, React would take the promise that newer browsers return as a clean-up function.
    void text.current?.scrollTo(0, 0);
  }, [topic]);

  return (
    <DialogContent initialFocus={text} className="top-0 right-0 left-auto flex h-dvh w-176 max-w-full translate-x-0 translate-y-0 flex-col gap-0 rounded-none p-0 sm:max-w-full">
      <div className="flex h-14 shrink-0 items-center gap-4 border-b pr-14 pl-6">
        <DialogTitle>Help</DialogTitle>
        <DialogDescription className="sr-only">What each method measures, and how to read its numbers.</DialogDescription>
        <Button variant="outline" size="sm" className="ml-auto" onClick={onTour}><Route aria-hidden /> Show me around</Button>
      </div>
      <div className="flex min-h-0 flex-1">
        <nav aria-label="Help topics" className="flex w-48 shrink-0 flex-col gap-5 overflow-y-auto border-r p-3">
          {GROUPS.map(([group, topics]) => (
            <div key={group}>
              <p className="px-2 pb-1 text-xs text-muted-foreground">{group}</p>
              <ul>
                {topics.map((t) => (
                  <li key={t}>
                    <button type="button" aria-current={t === topic ? "true" : undefined} onClick={() => onTopic(t)} className="w-full cursor-pointer rounded-md px-2 py-1.5 text-left outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring aria-[current]:bg-accent aria-[current]:font-medium">{titleOf(t)}</button>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </nav>
        <div ref={text} tabIndex={0} role="region" aria-label={titleOf(topic)} className="flex min-w-0 flex-1 flex-col gap-5 overflow-y-auto px-6 py-5 leading-6 outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset">
          <h3 className="text-lg font-medium">{titleOf(topic)}</h3>
          {isMethodKey(topic) ? <MethodTopic method={topic} /> : (topic === "start" ? START_HELP : INTERVAL_HELP).map((p) => <p key={p}>{p}</p>)}
        </div>
      </div>
    </DialogContent>
  );
}
