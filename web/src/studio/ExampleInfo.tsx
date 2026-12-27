/** The "i" beside the name of a loaded example, and the panel that it opens. */

import { lazy, Suspense } from "react";
import { Info } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogTrigger } from "@/components/ui/dialog";
import type { Example } from "./examples";
import type { Study } from "./useStudy";

const ExamplePane = lazy(() => import("./ExamplePane"));

/** The id of the element that the panel covers. */
export const TABLE_SIDE = "table-side";

export function ExampleInfo({ study, example, open, onOpen }: { study: Study; example: Example; open: boolean; onOpen: (open: boolean) => void }) {
  return (
    // The page stays in use: the results answer to clicks while the panel is open.
    <Dialog open={open} onOpenChange={onOpen} modal={false} disablePointerDismissal>
      <DialogTrigger render={<Button variant="ghost" size="icon-sm" aria-label="About this example" title="About this example" />}><Info aria-hidden /></DialogTrigger>
      <Suspense>{open && <ExamplePane study={study} example={example} />}</Suspense>
    </Dialog>
  );
}
