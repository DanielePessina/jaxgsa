/** The buttons that open the help, and the place that holds it. */

import { createContext, lazy, Suspense, use, useMemo, useState, type ReactNode } from "react";
import { CircleHelp } from "lucide-react";
import { Dialog } from "@/components/ui/dialog";
import { METHOD_FACTS, type MethodKey } from "./methodFacts";

/** A part of the help. `start` is the general part. */
export type HelpTopic = MethodKey | "start" | "intervals";

const HelpPane = lazy(() => import("./HelpPane"));

const OpenHelp = createContext<(topic: HelpTopic) => void>(() => {});

export const useHelp = () => use(OpenHelp);

export function HelpProvider({ onTour, children }: { onTour: () => void; children: ReactNode }) {
  const [topic, setTopic] = useState<HelpTopic>("start");
  const [open, setOpen] = useState(false);

  const show = useMemo(() => (next: HelpTopic) => {
    setTopic(next);
    setOpen(true);
  }, []);

  return (
    <OpenHelp value={show}>
      {children}
      <Dialog open={open} onOpenChange={setOpen}>
        <Suspense>
          {open && (
            <HelpPane
              topic={topic}
              onTopic={setTopic}
              onTour={() => {
                setOpen(false);
                onTour();
              }}
            />
          )}
        </Suspense>
      </Dialog>
    </OpenHelp>
  );
}

/** The small "?" beside the name of a method. */
export function MethodHelpButton({ method }: { method: MethodKey }) {
  const show = useHelp();
  const { title, measures } = METHOD_FACTS[method];

  return (
    <button type="button" aria-label={`Help for ${title}`} title={measures} onClick={() => show(method)} className="shrink-0 cursor-pointer rounded-full text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
      <CircleHelp aria-hidden className="size-3.5" />
    </button>
  );
}
