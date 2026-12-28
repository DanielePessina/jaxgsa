/**
 * The study form and the settings of a study, checked with Zod. Both can come
 * from storage or from a returned file, so nothing is trusted before it passes.
 */

import * as z from "zod";
import { DEFAULT_DESIGN_FORM, designConfig, designFormErrors, MAX_DESIGN_CELLS, runsOf, SIZE_KEY } from "@/site/designForm";
import { blankRow, rowToSpec } from "@/site/problemRows";
import { load, save } from "@/site/session";
import { isText, type RawTable } from "@/tables/cells";
import { MAX_CELL_TEXT, RECIPE_LABEL, type DesignRecipe } from "@/tables/exportTable";
import { matchName, RUN_ID } from "@/tables/interpret";
import { DESIGNS } from "./methodFacts";

// ---------------------------------------------------------------- the form

const rowSchema = z.object({
  name: z.string(), dist: z.enum(["uniform", "gaussian"]), low: z.string(), high: z.string(),
  mean: z.string(), variance: z.string(), gLow: z.string(), gHigh: z.string(),
});

const sizeSchema = z.object({
  baseN: z.string(), nTrajectories: z.string(), nLevels: z.string(), nSamples: z.string(), nPerCurve: z.string(), seed: z.string(),
});

const formSchema = z.object({
  inputs: z.array(rowSchema).min(1),
  outputs: z.array(z.object({ name: z.string() })).min(1),
  method: z.enum(DESIGNS),
  size: sizeSchema,
});

export type StudyDraft = z.infer<typeof formSchema>;

export const BLANK_DRAFT: StudyDraft = {
  inputs: [blankRow()], outputs: [{ name: "" }], method: "random", size: DEFAULT_DESIGN_FORM,
};

/** The form with its rules. Every message lands on the field to correct. */
export const studyForm = formSchema.superRefine((draft, ctx) => {
  const seen = new Set<string>();

  const checkName = (name: string, path: (string | number)[]) => {
    const key = matchName(name);

    if (key === "") ctx.addIssue({ code: "custom", path, message: "Give this a name." });
    else if (key === RUN_ID) ctx.addIssue({ code: "custom", path, message: `"${RUN_ID}" is reserved for the run numbers.` });
    else if (seen.has(key)) ctx.addIssue({ code: "custom", path, message: `"${name.trim()}" is used twice.` });
    seen.add(key);
  };

  draft.inputs.forEach((row, i) => {
    checkName(row.name, ["inputs", i, "name"]);
    const { error } = rowToSpec(row);

    if (error) ctx.addIssue({ code: "custom", path: ["inputs", i, "low"], message: `${error[0].toUpperCase()}${error.slice(1)}.` });
  });
  draft.outputs.forEach((o, i) => checkName(o.name, ["outputs", i, "name"]));

  for (const [key, message] of Object.entries(designFormErrors(draft.method, draft.size, draft.inputs.length))) {
    ctx.addIssue({ code: "custom", path: ["size", key], message });
  }
});

/** Call only with a form that passed `studyForm`. */
export function recipeOf(draft: StudyDraft): DesignRecipe {
  return recipeSchema.parse({
    method: draft.method,
    config: designConfig(draft.method, draft.size, draft.inputs.length),
    problem: { names: draft.inputs.map((i) => i.name.trim()), marginals: draft.inputs.map((i) => rowToSpec(i).spec) },
    outputs: draft.outputs.map((o) => o.name.trim()),
  });
}

// -------------------------------------------------------------- the settings

const uniform = z.object({ kind: z.literal("uniform"), low: z.number(), high: z.number() }).refine((m) => m.low < m.high);

const gaussian = z
  .object({ kind: z.literal("gaussian"), mean: z.number(), variance: z.number().positive(), low: z.number().optional(), high: z.number().optional() })
  .refine((m) => (m.low ?? -Infinity) < (m.high ?? Infinity));

const count = (max: number) => z.int().min(1).max(max);

const names = (max: number) =>
  z.array(z.string().max(200).refine((n) => n.trim() !== "")).min(1).max(max).refine((list) => new Set(list).size === list.length);

const shared = {
  problem: z
    .object({ names: names(2_000), marginals: z.array(z.union([uniform, gaussian])) })
    .refine((p) => p.names.length === p.marginals.length),
  outputs: names(2_000),
};

const recipeSchema = z
  .discriminatedUnion("method", [
    z.object({ method: z.literal("random"), config: z.object({ nSamples: count(4e6), seed: z.int() }), ...shared }),
    z.object({ method: z.literal("sobol"), config: z.object({ baseN: count(1 << 20), calcSecondOrder: z.literal(false), seed: z.int() }), ...shared }),
    z.object({ method: z.literal("morris"), config: z.object({ nTrajectories: count(1e6), nLevels: count(1e4), seed: z.int() }), ...shared }),
    z.object({ method: z.literal("kucherenko"), config: z.object({ nSamples: count(4e6), seed: z.int() }), ...shared }),
    z.object({ method: z.literal("efast"), config: z.object({ nPerCurve: count(1e6), M: count(100), seed: z.int() }), ...shared }),
  ])
  .refine(({ method, config, problem }) => {
    // Each value can be fine while together they ask for gigabytes.
    const D = problem.names.length;
    const size = new Map(Object.entries(config)).get(SIZE_KEY[method]);

    return runsOf(method, Number(size), D) * D <= MAX_DESIGN_CELLS;
  });

function parseWith<T>(schema: z.ZodType<T>, text: string | null | undefined): T | null {
  try {
    return schema.safeParse(JSON.parse(text ?? "null")).data ?? null;
  } catch {
    return null;
  }
}

const ownFile = z.object({ app: z.literal("jaxgsa-studio"), version: z.literal(1) });

/** The study a returned workbook belongs to. Null when it holds none, or when anything in it is off. */
export function findRecipe(table: RawTable): DesignRecipe | null {
  for (const sheet of table.sheets) {
    const text = sheet.rows.find((r) => r[0] === RECIPE_LABEL)?.[1] ?? null;

    if (isText(text) && text.length <= MAX_CELL_TEXT) return parseWith(ownFile, text) && parseWith(recipeSchema, text);
  }

  return null;
}

// ------------------------------------------------------ kept between visits

export const loadDraft = (): StudyDraft => parseWith(formSchema, load("form")) ?? BLANK_DRAFT;

export const saveDraft = (draft: StudyDraft): void => save("form", JSON.stringify(draft));

export const loadRecipe = (): DesignRecipe | null => parseWith(recipeSchema, load("study"));

export const saveRecipe = (recipe: DesignRecipe): void => save("study", JSON.stringify(recipe));
