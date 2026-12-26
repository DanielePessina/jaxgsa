/** Inputs pasted from a spreadsheet: a name, the lowest and the highest value. */

import { blankRow, type ProblemRow } from "@/site/problemRows";
import { cellText, isNumber } from "@/tables/cells";
import { guessDecimalMark, readNumber } from "@/tables/interpret";
import { readText } from "@/tables/readText";

/** Empty when the text is not a small table. A header row is skipped. */
export function rowsFromPaste(text: string): ProblemRow[] {
  if (!/\t/.test(text) && !/\n/.test(text.trim())) return [];
  const { rows, delimiter } = readText(text, "paste").sheets[0];
  const { mark } = guessDecimalMark(rows, delimiter);

  const read = rows.flatMap((r): (ProblemRow & { numeric: boolean })[] => {
    const name = cellText(r[0]).trim();

    if (name === "") return [];
    const [low, high] = [readNumber(r[1], mark), readNumber(r[2], mark)];

    // A cell that is not a number stays as it is, so the form can point at it.
    return [
      {
        ...blankRow(),
        name,
        low: isNumber(low) ? String(low) : cellText(r[1]),
        high: isNumber(high) ? String(high) : cellText(r[2]),
        numeric: isNumber(low) || isNumber(high),
      },
    ];
  });

  const hasHeader = read.length > 1 && !read[0].numeric && read[1].numeric;

  return read.slice(hasHeader ? 1 : 0).map(({ name, low, high }) => ({ ...blankRow(), name, low, high }));
}
