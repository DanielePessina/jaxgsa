/** Which methods the grid shows. Closed, it is one line, because the grid and the plot need the height. */

import { useId } from "react";
import { Check, ChevronRight, Plus } from "lucide-react";
import { METHOD_FACTS, METHOD_GROUPS, type MethodKey } from "./methodFacts";
import { listText } from "./text";
import type { Study } from "./useStudy";

const CHIP = "flex h-7 items-center gap-1 rounded-md border px-2 text-[0.8125rem] whitespace-nowrap outline-none focus-visible:ring-2 focus-visible:ring-ring";

/** The methods that cannot use the table, together when they share a reason. */
function byReason(left: Study["left"]): [string, MethodKey[]][] {
  const found = new Map<string, MethodKey[]>();

  for (const method of METHOD_GROUPS.flatMap(([, methods]) => methods)) {
    const reason = left.get(method);

    if (reason) found.set(reason, [...(found.get(reason) ?? []), method]);
  }

  return [...found];
}

export function MethodBox({ study, open, onOpen }: { study: Study; open: boolean; onOpen: (open: boolean) => void }) {
  const { methods, left, isOn, toggle } = study;
  const id = useId();
  const reasons = byReason(left);
  const off = METHOD_GROUPS.flatMap(([, keys]) => keys).length - left.size - methods.length;

  return (
    <section aria-label="Methods" data-tour="methods" className="@container shrink-0 rounded-lg border bg-card text-[0.8125rem]">
      <button type="button" aria-expanded={open} aria-controls={id} onClick={() => onOpen(!open)} className="flex min-h-8 w-full cursor-pointer items-center gap-2 rounded-lg px-3 text-left outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring">
        <ChevronRight aria-hidden className={`size-3.5 shrink-0 text-muted-foreground ${open ? "rotate-90" : ""}`} />
        <span className="font-medium">Methods</span>
        <span className="truncate text-muted-foreground">{[`${methods.length} on`, off > 0 && `${off} off`, left.size > 0 && `${left.size} cannot use these rows`].filter(Boolean).join(", ")}</span>
      </button>
      <div id={id} hidden={!open} className="px-3 pt-1 pb-3">
        <div className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 @max-[30rem]:grid-cols-1">
          {METHOD_GROUPS.map(([group, keys], g) => (
            <div key={group} role="group" aria-labelledby={`${id}-g${g}`} className="col-span-full grid grid-cols-subgrid">
              <span id={`${id}-g${g}`} className="leading-7 text-muted-foreground">{group}</span>
              <span className="flex flex-wrap gap-1.5">
                {keys.map((method) => {
                  const why = reasons.findIndex(([, list]) => list.includes(method));
                  const on = why < 0 && isOn(method);

                  // The button stays in the tab order, so that the keyboard reaches the reason too.
                  return why >= 0 ? (
                    <button key={method} type="button" aria-pressed={false} aria-disabled aria-describedby={`${id}-r${why}`} className={`${CHIP} cursor-default border-transparent bg-muted/60 text-muted-foreground`}>{METHOD_FACTS[method].title}</button>
                  ) : (
                    <button key={method} type="button" aria-pressed={on} onClick={() => toggle(method)} className={`${CHIP} cursor-pointer ${on ? "border-primary/60 bg-primary/10 font-medium" : "text-muted-foreground hover:bg-muted hover:text-foreground"}`}>
                      {on ? <Check aria-hidden className="size-3.5 text-primary" /> : <Plus aria-hidden className="size-3.5" />}{METHOD_FACTS[method].title}
                    </button>
                  );
                })}
              </span>
            </div>
          ))}
        </div>
        {reasons.length > 0 && (
          <ul aria-label="Methods left out" className="mt-3 flex flex-col gap-1 border-t pt-2 text-xs text-muted-foreground">
            {reasons.map(([reason, list], k) => <li key={reason} id={`${id}-r${k}`}>{listText(list.map((m) => METHOD_FACTS[m].title))}: {reason}.</li>)}
          </ul>
        )}
      </div>
    </section>
  );
}
