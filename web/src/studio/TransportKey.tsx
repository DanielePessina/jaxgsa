/** Optimal transport shows its index in two parts: a solid one, a hatched one, and a dotted line for the noise floor. */

import type { CSSProperties, ReactNode } from "react";
import type { ResultColumn } from "@/site/model";

export interface TransportParts {
  /** The shift of the mean. The rest of the index is the change of the spread or the shape. */
  shift: Float64Array;
  spread: Float64Array;
  /** The index of an input without any effect, the same for all inputs. */
  floor: number;
}

/** Null for every other method. */
export function transportParts(columns: ResultColumn[]): TransportParts | null {
  const values = (key: string) => columns.find((c) => c.key === key)?.values;
  const [shift, spread, noise] = [values("advective"), values("diffusive"), values("ot_dummy")];

  return shift && spread && noise ? { shift, spread, floor: noise[0] } : null;
}

export const hatched = (colour: string): CSSProperties => ({
  background: `repeating-linear-gradient(135deg, ${colour} 0 1.5px, color-mix(in oklab, ${colour} 14%, transparent) 1.5px 4.5px)`,
  boxShadow: `inset 0 0 0 1px ${colour}`,
});

/** The noise floor as a line. */
export const DOTTED = "border-l-2 border-dotted border-foreground/70";

const Entry = ({ mark, children }: { mark: ReactNode; children: ReactNode }) => (
  <span className="inline-flex items-center gap-1.5">{mark}{children}</span>
);

/** What the marks of the bar stand for. */
export function TransportKey({ colour, children }: { colour: string; children?: ReactNode }) {
  return (
    <p className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {children}
      <Entry mark={<span aria-hidden className="h-2.5 w-5 opacity-85" style={{ background: colour }} />}>shift of the mean</Entry>
      <Entry mark={<span aria-hidden className="h-2.5 w-5" style={hatched(colour)} />}>change of the spread or the shape</Entry>
      <Entry mark={<span aria-hidden className={`h-3.5 ${DOTTED}`} />}>noise floor: an input without any effect</Entry>
    </p>
  );
}
