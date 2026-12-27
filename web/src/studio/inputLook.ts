/** The colour of an input, the same in the table, the grid and the plot. The name and a mark always stand beside it. */

/** With more inputs than this, colours of their own can no longer be told apart. */
const OWN_COLOURS = 6;

export function inputColour(count: number, at: number, selected: boolean): string {
  if (count <= OWN_COLOURS) return `var(--hue-${at + 1})`;

  return selected ? "var(--selected)" : "var(--unselected)";
}
