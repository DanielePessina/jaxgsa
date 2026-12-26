/**
 * From a raw table to columns with a meaning. Everything here is a guess the
 * user can see and change: the header row, the decimal mark, the role of
 * each column. Nothing is dropped here, only reported.
 */

import {
  address,
  cellText,
  columnLetter,
  isBlank,
  isNote,
  isNumber,
  isText,
  type Cell,
  type RawSheet,
} from "./cells";

export type DecimalMark = "point" | "comma";

export type Role = "input" | "output" | "ignore";

export interface BadCell {
  /** 0-based position in the sheet. */
  row: number;
  address: string;
  /** What is wrong, in plain words, without the address. */
  problem: string;
}

export interface TableColumn {
  index: number;
  letter: string;
  name: string;
  kind: "number" | "text" | "date" | "empty";
  /** How many cells hold a usable number. */
  numbers: number;
  /** Cells that would be a problem if the column were used as numbers. */
  bad: BadCell[];
  min: number;
  max: number;
  /** The same number in every row. */
  constant: boolean;
  /** Up to four different values, to recognise a column by eye. */
  examples: string[];
  /** Mixed a three-digit whole number and a point-grouped number, while the file settles no decimal mark. */
  decimalAmbiguous: { whole: string; point: string } | null;
}

export interface Interpretation {
  /** 0-based header row, or null when the table has no header. */
  headerRow: number | null;
  decimalMark: DecimalMark;
  /** True when the cells do not settle which decimal mark is meant. */
  decimalUnclear: boolean;
  columns: TableColumn[];
  /** 0-based sheet rows that hold data. Fully blank rows are not in here. */
  dataRows: number[];
  notes: string[];
  /** A fault that stops the table from being used, or null. */
  error: string | null;
}

const POINT_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

const COMMA_RE = /^[+-]?(?:\d+,?\d*|,\d+)(?:[eE][+-]?\d+)?$/;

/** Digits grouped in threes by commas: "1,234" is 1234 or 1.234. */
const GROUPED_RE = /^[+-]?\d{1,3}(?:,\d{3})+$/;

/** Digits grouped in threes by points: "1.234" is 1234 or 1.234. A leading 0 is a decimal. */
const POINT_GROUPED_RE = /^[+-]?[1-9]\d{0,2}(?:\.\d{3})+$/;

const shorten = (s: string) => (s.length > 40 ? `${s.slice(0, 39)}…` : s);

/** Read one cell as a number, or say in plain words why it is not one. */
export function readNumber(cell: Cell | undefined, mark: DecimalMark): number | string {
  if (cell === undefined || isBlank(cell)) return "is blank";

  if (isNumber(cell)) return Number.isFinite(cell) ? cell : `holds ${cell}, which is not a finite number`;

  if (cell === true || cell === false) return `holds ${String(cell).toUpperCase()}, not a number`;

  if (cell !== null && isNote(cell)) {
    switch (cell.note) {
      case "error":
        return `holds the error ${cell.text}`;
      case "formula":
        return `holds the formula ${shorten(cell.text)} without a saved result. Open the file in Excel and save it`;
      case "date":
        return `holds a date (${cell.text}), not a number`;
      case "other":
        return `holds ${cell.text}, not a number`;
    }
  }

  // A Unicode minus means the same as a hyphen here.
  const text = cellText(cell).trim().replace(/^\u2212/, "-");

  if ((mark === "point" ? POINT_RE : COMMA_RE).test(text)) {
    const value = Number(mark === "comma" ? text.replace(",", ".") : text);

    return Number.isFinite(value) ? value : `holds ${shorten(text)}, which is too large`;
  }

  const quoted = `"${shorten(text)}"`;

  if (mark === "point" && COMMA_RE.test(text)) {
    return `holds ${quoted}. The comma can mean decimals or thousands`;
  }

  if (mark === "comma" && POINT_RE.test(text)) {
    return `holds ${quoted}. The point can mean decimals or thousands`;
  }

  if (/^[+-]?[\d.,]+\s*%$/.test(text)) return `holds ${quoted}. Remove the % sign`;

  return `holds ${quoted}, not a number`;
}

/** Choose the decimal mark from all text cells of the sheet. */
export function guessDecimalMark(rows: Cell[][]) {
  let points = 0;
  let commas = 0;
  let grouped = 0;

  for (const row of rows) {
    for (const cell of row) {
      if (!isText(cell)) continue;
      const text = cell.trim();

      if (GROUPED_RE.test(text)) grouped++;
      else if (text.includes(",") && COMMA_RE.test(text)) commas++;
      else if (text.includes(".") && POINT_RE.test(text)) points++;
    }
  }

  const mark: DecimalMark = commas > points ? "comma" : "point";

  return { mark, unclear: (points > 0 && commas > 0) || (grouped > 0 && commas === 0) };
}

const looksNumeric = (cell: Cell | undefined): boolean =>
  cell !== undefined &&
  cell !== null &&
  (isNumber(cell) || (isText(cell) && (POINT_RE.test(cell.trim()) || COMMA_RE.test(cell.trim()))));

/**
 * The header is the first row that is about as wide as the table and is
 * mostly text. A table that starts with a wide row of numbers has none.
 */
export function guessHeaderRow(rows: Cell[][]): number | null {
  const filled = (r: Cell[]) => r.reduce<number>((n, c) => n + (isBlank(c) ? 0 : 1), 0);

  const sample = rows
    .slice(0, 200)
    .flatMap((r) => (filled(r) > 0 ? [filled(r)] : []))
    .sort((a, b) => a - b);

  if (sample.length === 0) return null;
  const usual = sample[Math.floor(sample.length / 2)];
  const enough = Math.max(1, Math.ceil(usual * 0.6));

  for (let r = 0; r < Math.min(rows.length, 60); r++) {
    const n = filled(rows[r]);

    if (n < enough) continue;
    const numeric = rows[r].filter(looksNumeric).length;

    return numeric <= n / 2 ? r : null;
  }

  return 0;
}

export interface InterpretOptions {
  headerRow?: number | null;
  decimalMark?: DecimalMark;
}

/** Read a sheet as a table. Options left out are guessed. */
export function interpretSheet(sheet: RawSheet, options: InterpretOptions = {}): Interpretation {
  const { rows } = sheet;
  const headerRow = options.headerRow === undefined ? guessHeaderRow(rows) : options.headerRow;
  const first = headerRow === null ? 0 : headerRow + 1;
  const dataRows: number[] = [];
  const notes: string[] = [];

  let blankRows = 0;
  let lastFilled = first - 1;
  let width = headerRow === null ? 0 : rows[headerRow].length;

  for (let r = first; r < rows.length; r++) {
    if (rows[r].every((c) => isBlank(c))) {
      blankRows++;
      continue;
    }

    dataRows.push(r);
    lastFilled = r;
    width = Math.max(width, rows[r].length);
  }

  // Blank rows after the last data row are not worth a note.
  const inner = blankRows - (rows.length - 1 - lastFilled);
  let error: string | null = null;

  if (headerRow === null) notes.push("No row with column names was found, so row 1 is read as data.");

  if (headerRow !== null && dataRows.length > 0 && dataRows.every((r) => rows[r].length >= rows[headerRow].length + 2)) {
    error = "Every data row has at least two cells more than the header row. Values may be in the wrong columns. Check the separators and the decimal mark in your file.";
  }

  if (inner > 0) notes.push(`${inner} blank row${inner === 1 ? " was" : "s were"} skipped.`);

  const guess = guessDecimalMark(dataRows.map((r) => rows[r]));
  const decimalMark = options.decimalMark ?? guess.mark;

  if (decimalMark === "comma") notes.push('Decimals use a comma, so "1,5" was read as 1.5.');

  // R write.table with row names writes a header one raw cell shorter than the
  // data rows. Use it only when the first column is row names and the last
  // column holds numbers.
  let headerCells: Cell[] | null = null;

  if (headerRow !== null && sheet.delimiter !== undefined && dataRows.length > 0) {
    const headerRaw = rows[headerRow];
    const dataRaw = dataRows.map((r) => rows[r].length);
    const dataWidth = dataRaw[0];
    const rawOneLess = dataRaw.every((w) => w === dataWidth) && headerRaw.length === dataWidth - 1;

    if (rawOneLess) {
      const firstCells = dataRows.map((r) => rows[r][0]);
      const firstTexts = firstCells.map((cell) => cellText(cell).trim());
      const firstNumbers = firstCells.map((cell) => readNumber(cell, decimalMark));
      const filledFirst = firstCells.every((cell) => !isBlank(cell));
      const uniqueFirst = new Set(firstTexts).size === firstTexts.length;
      const allText = firstNumbers.every((value) => !isNumber(value));
      const sequence = firstNumbers.every((value, i) => isNumber(value) && value === i + 1);
      const firstHeader = cellText(headerRaw[0]).trim();
      const lastColumn = dataWidth - 1;
      let lastFilled = 0;
      let lastNumbers = 0;

      for (const r of dataRows) {
        const cell = rows[r][lastColumn];

        if (!isBlank(cell)) {
          lastFilled++;

          if (isNumber(readNumber(cell, decimalMark))) lastNumbers++;
        }
      }

      const lastMostlyNumbers = lastFilled > 0 && lastNumbers > lastFilled / 2;

      if (filledFirst && uniqueFirst && (allText || sequence) && !ID_RE.test(firstHeader) && lastMostlyNumbers) {
        headerCells = [null, ...headerRaw];
        notes.push(
          `The header row has one cell fewer than the rows. It is read as R's write.table layout: the first column has no name.`,
        );
      }
    }
  }

  // On a text table that can use a comma as decimal mark, a column that mixes
  // a three-digit whole number with a point-grouped number is ambiguous only
  // when no cell of the file settles the mark.
  const dataCells = dataRows.flatMap((r) => rows[r]);
  const texts = dataCells.flatMap((cell) => (isText(cell) ? [cell.trim()] : []));
  const settledPoint = texts.some((text) => text.includes(".") && POINT_RE.test(text) && !POINT_GROUPED_RE.test(text));
  const settledComma = texts.some((text) => text.includes(",") && COMMA_RE.test(text) && !GROUPED_RE.test(text));

  const mayBePoint =
    options.decimalMark === undefined && sheet.delimiter !== "," && !settledPoint && !settledComma;

  const taken = new Set<string>();
  const columns: TableColumn[] = [];
  let ambiguousColumns = false;

  for (let c = 0; c < width; c++) {
    const header = headerRow === null ? "" : cellText(headerCells ? headerCells[c] : rows[headerRow][c]).replace(/\s+/g, " ").trim();
    let numbers = 0;
    let dates = 0;
    let filled = 0;
    let min = Infinity;
    let max = -Infinity;
    const bad: BadCell[] = [];
    const examples = new Set<string>();
    let wholeExample: string | null = null;
    let pointExample: string | null = null;

    for (const r of dataRows) {
      const cell = rows[r][c];

      if (!isBlank(cell)) {
        filled++;

        if (examples.size < 4) examples.add(shorten(cellText(cell)));

        if (cell !== null && cell !== undefined && isNote(cell) && cell.note === "date") dates++;
      }

      if (isText(cell)) {
        const text = cell.trim();

        if (wholeExample === null && /^[+-]?[1-9]\d{2}$/.test(text)) wholeExample = text;
        else if (pointExample === null && POINT_GROUPED_RE.test(text)) pointExample = text;
      }

      const value = readNumber(cell, decimalMark);

      if (isNumber(value)) {
        numbers++;
        min = Math.min(min, value);
        max = Math.max(max, value);
      } else {
        bad.push({ row: r, address: address(r, c), problem: value });
      }
    }

    // A column with neither a name nor a value is only padding.
    if (filled === 0 && header === "") continue;

    const base = header === "" ? `Column ${columnLetter(c)}` : header;
    let name = base;

    for (let k = 2; taken.has(name); k++) name = `${base} (${k})`;
    taken.add(name);

    if (name !== base) {
      notes.push(`Two columns are called "${base}". Column ${columnLetter(c)} is shown as "${name}".`);
    } else if (header === "" && headerRow !== null) {
      notes.push(`Column ${columnLetter(c)} has no name in the header row.`);
    }

    const decimalAmbiguous =
      mayBePoint && wholeExample !== null && pointExample !== null
        ? { whole: wholeExample, point: pointExample }
        : null;

    if (decimalAmbiguous) ambiguousColumns = true;

    const kind = decimalAmbiguous
      ? "number"
      : filled === 0 ? "empty" : numbers >= filled / 2 ? "number" : dates >= filled / 2 ? "date" : "text";

    columns.push({
      index: c,
      letter: columnLetter(c),
      name,
      kind,
      numbers,
      // Nearly every cell of a text column is "bad", so only a few are kept.
      bad: kind === "number" ? bad : bad.slice(0, 100),
      min,
      max,
      constant: numbers > 0 && min === max,
      examples: [...examples],
      decimalAmbiguous,
    });
  }

  return {
    headerRow,
    decimalMark,
    decimalUnclear: options.decimalMark === undefined && (guess.unclear || ambiguousColumns),
    columns,
    dataRows,
    notes,
    error,
  };
}

// ---------------------------------------------------------------------------
// Roles
// ---------------------------------------------------------------------------

export interface RoleGuess {
  role: Role;
  /** Why, in a few words the user can check. */
  reason: string;
  /** Set when the name does not settle the role: a sentence that asks for a check. */
  doubt?: string;
}

export const RUN_ID = "run_id";

const ID_RE = /^(?:(?:sample|run|exp|experiment|trial|case|test|row|batch|sim|simulation)[\s_.-]*)?(?:id|no\.?|nr\.?|num|number|index|idx|#)$|^(?:run|trial|case|row|index|unnamed: 0|samples?|specimens?|replicates?|rep|batch|experiments?|measurement|plate|well|vial)$/i;

const OUTPUT_RE =
  /^y\d*$|^y[_\s]|^f\(x\)$|\b(?:outputs?|results?|responses?|targets?|objectives?|yields?|purity|conversion|selectivity|costs?|loss|error|efficiency|quality|score|kpi|qoi)\b|_t[+-]?\d+(?:\.\d+)?$/i;

/** "product_yield" and "productYield" both hold the word "yield". */
const words = (name: string) => name.replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/[_.]+/g, " ");

const soundsLikeOutput = (name: string) => OUTPUT_RE.test(name) || OUTPUT_RE.test(words(name));

const PERCENT_RE = /^[+-]?[\d.,]+\s*%$/;

const FORTRAN_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)[dD][+-]?\d+$/;

const THOUSANDS_COMMA_RE = /^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$/;

const THOUSANDS_POINT_RE = /^[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?$/;

const THOUSANDS_SPACE_RE = /^[+-]?\d{1,3}(?:[\u00A0\u202F ]\d{3})+(?:[.,]\d+)?$/;

const THOUSANDS_QUOTE_RE = /^[+-]?\d{1,3}(?:['’]\d{3})+(?:[.,]\d+)?$/;

const UNIT_NUMBER_RE = /^[+-]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][+-]?\d+)?\s*(?:°[A-Za-z]?|[A-Za-zµμΩ][A-Za-z0-9µμΩ°/^·*-]*)$/;

interface TextColumnReason {
  reason: "percent" | "units" | "thousands" | "fortran" | "formula";
  example: string;
}

/** Why a text column looks like numbers that were not read, or null. */
function textNumberReason(sheet: RawSheet, column: TableColumn, rows: number[]): TextColumnReason | null {
  const cells = rows.flatMap((r) => {
    const cell = sheet.rows[r][column.index];

    return isBlank(cell) ? [] : [cell];
  });

  const texts = cells.map((cell) => cellText(cell).trim());
  const formulas = cells.filter((cell) => isNote(cell) && cell.note === "formula").length;

  if (formulas * 2 > cells.length) return { reason: "formula", example: "" };

  const categories: [TextColumnReason["reason"], RegExp][] = [
    ["percent", PERCENT_RE],
    ["fortran", FORTRAN_RE],
    ["units", UNIT_NUMBER_RE],
    ["thousands", THOUSANDS_COMMA_RE],
    ["thousands", THOUSANDS_POINT_RE],
    ["thousands", THOUSANDS_SPACE_RE],
    ["thousands", THOUSANDS_QUOTE_RE],
  ];

  const found = new Map<TextColumnReason["reason"], { count: number; example: string }>();

  for (const [reason, pattern] of categories) {
    const matches = texts.filter((text) => pattern.test(text));

    if (matches.length * 2 > cells.length) found.set(reason, { count: matches.length, example: matches[0] });
  }

  const best = [...found.entries()].sort((a, b) => b[1].count - a[1].count)[0];

  return best ? { reason: best[0], example: best[1].example } : null;
}

interface IgnoredText {
  reason: string;
  doubt: string;
}

function ignoredTextNote(name: string, reason: TextColumnReason["reason"], example: string): IgnoredText {
  switch (reason) {
    case "percent":
      return {
        reason: "numbers with a % sign",
        doubt: `"${name}" is ignored, because its cells hold numbers with a % sign. Remove the % sign to use the column.`,
      };
    case "units":
      return {
        reason: "numbers with units",
        doubt: `"${name}" is ignored, because its cells hold numbers with units, such as "${example}". Remove the units to use the column.`,
      };
    case "thousands":
      return {
        reason: "numbers with thousands marks",
        doubt: `"${name}" is ignored, because its cells hold numbers with thousands marks, such as "${example}". Remove the thousands marks to use the column.`,
      };
    case "fortran":
      return {
        reason: "numbers with a D exponent",
        doubt: `"${name}" is ignored, because its cells hold numbers with a D exponent, such as "${example}". Use E for the exponent to use the column.`,
      };
    case "formula":
      return {
        reason: "formulas without a saved result",
        doubt: `"${name}" is ignored, because its cells hold formulas without a saved result. Open the file in Excel and save it to use the column.`,
      };
  }
}

function isCounter(value: (row: number) => number | string, rows: number[]): boolean {
  if (rows.length < 3) return false;
  const start = value(rows[0]);

  return isNumber(start) && (start === 0 || start === 1) && rows.every((r, i) => value(r) === start + i);
}

function isConstant(value: (row: number) => number | string, rows: number[]): boolean {
  const numbers = rows.flatMap((r) => {
    const number = value(r);

    return isNumber(number) ? [number] : [];
  });

  return numbers.length > 0 && numbers.every((v) => v === numbers[0]);
}

/**
 * Guess the role of every column. With `known` (a design made here), names
 * settle the inputs. Otherwise column names decide, and as a last resort the
 * last number column is taken as the output.
 */
export function guessRoles(
  sheet: RawSheet,
  table: Interpretation,
  known?: { inputs: string[]; outputs?: string[] },
  rows: number[] = table.dataRows,
): Map<number, RoleGuess> {
  const roles = new Map<number, RoleGuess>();
  const open: TableColumn[] = [];
  const indexOf = (name: string) => findColumn(table.columns, name)?.index;
  const knownInputs = new Set(known?.inputs.map(indexOf));
  const knownOutputs = new Set(known?.outputs?.map(indexOf));
  const counters = new Set<number>();
  let resultLikeIgnored = false;

  for (const c of table.columns) {
    const ignore = (reason: string) => roles.set(c.index, { role: "ignore", reason });
    const cellAt = (r: number) => readNumber(sheet.rows[r][c.index], table.decimalMark);

    if (matchName(c.name) === RUN_ID) ignore("used to match rows");
    else if (knownInputs.has(c.index)) {
      roles.set(c.index, { role: "input", reason: "an input of your study" });
    } else if (knownOutputs.has(c.index)) {
      roles.set(c.index, { role: "output", reason: "a result of your study" });
    } else if (c.kind === "empty") ignore("no values");
    else if (c.kind === "date") ignore("dates");
    else if (c.kind === "text") {
      ignore("text, not numbers");

      const grouped = rows.flatMap((r) => {
        const text = cellText(sheet.rows[r][c.index]).trim();

        return GROUPED_RE.test(text) ? [text] : [];
      });

      const reason = textNumberReason(sheet, c, rows);

      if (grouped.length > rows.length / 4) {
        roles.set(c.index, {
          role: "ignore",
          reason: "numbers with a comma that can mean two things",
          doubt: `"${c.name}" is ignored, because "${grouped[0]}" can mean two different numbers. Remove the thousands commas in your file, or set Decimals to 1,5.`,
        });

        if (soundsLikeOutput(c.name)) resultLikeIgnored = true;
      } else if (reason) {
        const note = ignoredTextNote(c.name, reason.reason, reason.example);
        roles.set(c.index, { role: "ignore", reason: note.reason, doubt: note.doubt });

        if (soundsLikeOutput(c.name)) resultLikeIgnored = true;
      }
    }
    else if (ID_RE.test(c.name)) ignore("looks like a row number or ID");
    else if (isConstant(cellAt, rows)) ignore("the same value in every row");
    else {
      const counts = isCounter(cellAt, rows);

      // A real input can also go 0, 1, 2, so only a column without a name is dropped.
      if (counts && c.name === `Column ${c.letter}`) ignore("counts the rows");
      else {
        if (counts) counters.add(c.index);
        open.push(c);
      }
    }
  }

  if (known) {
    // With the study's own result column there, any other column is an extra.
    const found = [...roles.values()].some((g) => g.role === "output");

    for (const c of open) {
      roles.set(
        c.index,
        found || counters.has(c.index)
          ? { role: "ignore", reason: "not part of your study", doubt: `"${c.name}" is not part of your study, so it is ignored.` }
          : { role: "output", reason: "not an input of your study", doubt: `"${c.name}" is not in your study. It is used as a result.` },
      );
    }

    return roles;
  }

  const firstNamed = open.findIndex((c) => soundsLikeOutput(c.name));

  open.forEach((c, i) => {
    let guess: RoleGuess;

    if (soundsLikeOutput(c.name)) guess = { role: "output", reason: "the name sounds like a result" };
    else if (firstNamed > 0 && i > firstNamed) {
      guess = {
        role: "output",
        reason: `comes after "${open[firstNamed].name}"`,
        doubt: `"${c.name}" is used as an output only because it comes after "${open[firstNamed].name}". Set it to Input if you chose its values.`,
      };
    }
    else if (firstNamed < 0 && !resultLikeIgnored && i === open.length - 1 && i > 0) {
      guess = {
        role: "output",
        reason: "the last number column",
        doubt: `No column name sounds like a result, so only the last number column, "${c.name}", is used as an output. Check the use of each column.`,
      };
    } else if (counters.has(c.index)) {
      guess = {
        role: "input",
        reason: "a number column",
        doubt: `"${c.name}" goes up by 1 in every row, like a row number. It is used as an input.`,
      };
    } else guess = { role: "input", reason: "a number column" };
    roles.set(c.index, guess);
  });

  return roles;
}

/** Only letters and digits. R and MATLAB turn "Catalyst (g/L)" into "Catalyst..g.L.". */
const looseName = (name: string) => matchName(name).replace(/[^\p{L}\p{N}]/gu, "");

/** The column called `name`. A name that lost its punctuation counts when only one fits. */
export function findColumn(columns: TableColumn[], name: string): TableColumn | undefined {
  const exact = columns.find((c) => matchName(c.name) === matchName(name));

  if (exact) return exact;
  const loose = columns.filter((c) => looseName(c.name) !== "" && looseName(c.name) === looseName(name));

  return loose.length === 1 ? loose[0] : undefined;
}

/** Names compare without case, outer spaces, or the quote that guards exports. */
export function matchName(name: string): string {
  return name.replace(/^'(?=[=+\-@])/, "").replace(/\s+/g, " ").trim().toLowerCase();
}

// ---------------------------------------------------------------------------
// Ranges
// ---------------------------------------------------------------------------

export interface RangeGuess {
  low: number;
  high: number;
}

/** Round to 15 significant digits, so 0.30000000000000004 reads as 0.3 at any size. */
function tidy(value: number): number {
  return Number(value.toPrecision(15));
}

/** Widen to the nearest round numbers: 60.07 to 89.94 becomes 60 to 90. */
export function roundOutward({ low, high }: RangeGuess): RangeGuess {
  const span = high - low;

  if (!(span > 0) || !Number.isFinite(span)) return { low, high };
  const raw = span / 40;

  if (!(raw > 0)) return { low, high };
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw * 0.999) ?? raw;
  const roundedLow = tidy(Math.floor(low / step + 1e-9) * step);
  const roundedHigh = tidy(Math.ceil(high / step - 1e-9) * step);

  // The display rounding must never move an end inwards or make the range empty.
  return {
    low: roundedLow <= low ? roundedLow : low,
    high: roundedHigh >= high ? roundedHigh : high,
  };
}
