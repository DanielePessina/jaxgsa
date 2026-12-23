/**
 * Pure logic behind the size of a study: defaults, inline checks, and the
 * settings that make the design.
 */

import { minNPerCurve } from "@/jaxgsa/efast/sample";
import { kucherenkoRuns } from "@/jaxgsa/kucherenko/sample";
import { isPowerOfTwo } from "@/jaxgsa/sampling";
import { saltelliStep } from "@/jaxgsa/sobol/sample";
import { EFAST_LOW_N } from "./analysisGuards";
import type { DesignConfig, DesignMethod } from "./model";

/** Every design field, kept as text so a cleared input stays cleared. */
export interface DesignForm {
  baseN: string;
  nTrajectories: string;
  nLevels: string;
  nSamples: string;
  /** Empty means "use the studio default" (see `efastDefaultPoints`). */
  nPerCurve: string;
  seed: string;
}

export const DEFAULT_DESIGN_FORM: DesignForm = {
  baseN: "128",
  nTrajectories: "20",
  nLevels: "4",
  nSamples: "1024",
  nPerCurve: "",
  seed: "0",
};

/** Runs times inputs of one design. It protects the browser's memory. */
export const MAX_DESIGN_CELLS = 5_000_000;

/** eFAST interference factor used by the browser design. */
const EFAST_M = 4;

/** eFAST minimum points per curve: 4*M^2*max(D-1, 1) + 1. */
export function efastMinPoints(D: number): number {
  return minNPerCurve(D, EFAST_M);
}

/**
 * Points per curve used when the field is empty. Above the hard minimum,
 * because a curve near the minimum biases the indices without any error.
 */
export function efastDefaultPoints(D: number): number {
  return Math.max(efastMinPoints(D), EFAST_LOW_N);
}

const DESIGN_FORM_KEYS = ["baseN", "nTrajectories", "nLevels", "nSamples", "nPerCurve", "seed"] as const satisfies readonly (keyof DesignForm)[];

/** What storage may hold for the form. Any field can be wrong at run time. */
export type StoredForm = Partial<Record<keyof DesignForm, string>> | null;

function isText(value: string | undefined): value is string {
  return Object.prototype.toString.call(value) === "[object String]";
}

/**
 * Keep only stored fields that are strings; the rest fall back to the
 * defaults. A stale or hand-edited entry must not break the form.
 */
export function mergeStoredForm(stored: StoredForm): DesignForm {
  const form: DesignForm = { ...DEFAULT_DESIGN_FORM };

  if (stored === null) return form;

  for (const key of DESIGN_FORM_KEYS) {
    const value = stored[key];

    if (isText(value)) form[key] = value;
  }

  return form;
}

function isInt(text: string): boolean {
  return text.trim() !== "" && Number.isInteger(Number(text));
}

/** Field name to message, for every field of `method` that is not valid. */
export function designFormErrors(
  method: DesignMethod,
  form: DesignForm,
  D: number,
): Partial<Record<keyof DesignForm, string>> {
  const errors: Partial<Record<keyof DesignForm, string>> = {};

  if (!isInt(form.seed)) errors.seed = "Seed must be a whole number.";

  if (method === "sobol") {
    const n = Number(form.baseN);

    if (!isInt(form.baseN) || n < 16 || !isPowerOfTwo(n)) {
      errors.baseN = "Base N must be a power of 2, at least 16 (16, 32, 64, …).";
    }
  } else if (method === "morris") {
    if (!isInt(form.nTrajectories) || Number(form.nTrajectories) < 2) {
      errors.nTrajectories = "Use a whole number, at least 2.";
    }

    if (!isInt(form.nLevels) || Number(form.nLevels) < 2) {
      errors.nLevels = "Use a whole number, at least 2.";
    }
  } else if (method === "kucherenko") {
    if (!isInt(form.nSamples) || Number(form.nSamples) < 2) {
      errors.nSamples = "Use a whole number, at least 2.";
    }
  } else if (form.nPerCurve.trim() !== "") {
    const min = efastMinPoints(D);

    if (!isInt(form.nPerCurve) || Number(form.nPerCurve) < min) {
      errors.nPerCurve = `Use a whole number, at least ${min}.`;
    }
  }

  const key = SIZE_KEY[method];
  const size = Number(form[key] || efastDefaultPoints(D));

  if (errors[key] === undefined && runsOf(method, size, D) * D > MAX_DESIGN_CELLS) {
    errors[key] = `This makes a table of more than ${MAX_DESIGN_CELLS.toLocaleString("en")} cells. Use a smaller number.`;
  }

  return errors;
}

/** The `generateDesign` config for `method`. Call only when the form has no errors. */
export function designConfig(method: DesignMethod, form: DesignForm, D: number): DesignConfig {
  const seed = Number(form.seed);

  if (method === "sobol") return { baseN: Number(form.baseN), calcSecondOrder: false, seed };

  if (method === "morris") {
    return {
      nTrajectories: Number(form.nTrajectories),
      nLevels: Number(form.nLevels),
      seed,
    };
  }

  if (method === "kucherenko") return { nSamples: Number(form.nSamples), seed };

  return { nPerCurve: Number(form.nPerCurve || efastDefaultPoints(D)), M: EFAST_M, seed };
}

/** Upper bound on model runs for valid settings. */
export function runsOf(method: DesignMethod, size: number, D: number): number {
  if (method === "sobol") return size * saltelliStep(D, false);

  if (method === "morris") return size * (D + 1);

  // Kucherenko reads the size as a minimum run budget and rounds base N up to a power of 2.
  return method === "kucherenko" ? kucherenkoRuns(size, D) : size * D;
}

/** The setting that decides how many runs a method makes. */
export const SIZE_KEY = {
  sobol: "baseN",
  morris: "nTrajectories",
  kucherenko: "nSamples",
  efast: "nPerCurve",
} as const satisfies Record<DesignMethod, keyof DesignForm>;

/** Upper bound on model runs for the form, or null when the form is not valid. */
export function plannedRuns(method: DesignMethod, form: DesignForm, D: number): number | null {
  if (Object.keys(designFormErrors(method, form, D)).length > 0) return null;

  return runsOf(method, Number(form[SIZE_KEY[method]] || efastDefaultPoints(D)), D);
}
