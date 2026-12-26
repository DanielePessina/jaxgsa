/** The colour of an input, the same in the table, the grid and the plot. The name and a mark always stand beside it. */

import type { EngineKey } from "./engines";

/** With more inputs than this, colours of their own can no longer be told apart. */
const OWN_COLOURS = 6;

export function inputColour(engine: EngineKey, count: number, at: number, selected: boolean): string {
  if (engine === "jax" && count <= OWN_COLOURS) return `var(--hue-${at + 1})`;

  return selected ? "var(--selected)" : "var(--unselected)";
}
