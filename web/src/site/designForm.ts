/**
 * Pure logic behind the size of a study: defaults, inline checks, and the
 * settings that make the design.
 */

import { minNPerCurve } from "@/jaxgsa/efast/sample";
import { kucherenkoRuns } from "@/jaxgsa/kucherenko/sample";
import { isPowerOfTwo } from "@/jaxgsa/sampling";
import { saltelliStep } from "@/jaxgsa/sobol/sample";
import { EFAST_LOW_N } from "./analysisGuards";
import type { DesignConfig, DesignKind } from "./model";

/** Every design field, kept as text so a cleared input stays cleared. */
export interface DesignForm {
  baseN: string;
  nTrajectories: string;
  nLevels: string;
  /** The runs of a random sample, and the runs to aim for with Kucherenko. */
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

function isInt(text: string): boolean {
  return text.trim() !== "" && Number.isInteger(Number(text));
}

/** Field name to message, for every field of `method` that is not valid. */
export function designFormErrors(
  method: DesignKind,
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
  } else if (method === "random" || method === "kucherenko") {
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

/** Python's warning for an odd number of Morris levels, or null. */
export function morrisLevelsWarning(text: string): string | null {
  const trimmed = text.trim();

  if (!/^[+-]?\d+$/.test(trimmed)) return null;
  const levels = Number(trimmed);

  if (levels < 2 || levels % 2 === 0) return null;

  return `Levels per input is odd (${levels}). Grid levels are not equally probable and steps land off-grid; an even value is recommended.`;
}

/** The `generateDesign` config for `method`. Call only when the form has no errors. */
export function designConfig(method: DesignKind, form: DesignForm, D: number): DesignConfig {
  const seed = Number(form.seed);

  if (method === "sobol") return { baseN: Number(form.baseN), calcSecondOrder: false, seed };

  if (method === "morris") {
    return {
      nTrajectories: Number(form.nTrajectories),
      nLevels: Number(form.nLevels),
      seed,
    };
  }

  if (method === "random" || method === "kucherenko") return { nSamples: Number(form.nSamples), seed };

  return { nPerCurve: Number(form.nPerCurve || efastDefaultPoints(D)), M: EFAST_M, seed };
}

/** Upper bound on model runs for valid settings. */
export function runsOf(method: DesignKind, size: number, D: number): number {
  if (method === "random") return size;

  if (method === "sobol") return size * saltelliStep(D, false);

  if (method === "morris") return size * (D + 1);

  // Kucherenko reads the size as a minimum run budget and rounds base N up to a power of 2.
  return method === "kucherenko" ? kucherenkoRuns(size, D) : size * D;
}

/** The setting that decides how many runs a method makes. */
export const SIZE_KEY = {
  random: "nSamples",
  sobol: "baseN",
  morris: "nTrajectories",
  kucherenko: "nSamples",
  efast: "nPerCurve",
} as const satisfies Record<DesignKind, keyof DesignForm>;

/** Upper bound on model runs for the form, or null when the form is not valid. */
export function plannedRuns(method: DesignKind, form: DesignForm, D: number): number | null {
  if (Object.keys(designFormErrors(method, form, D)).length > 0) return null;

  return runsOf(method, Number(form[SIZE_KEY[method]] || efastDefaultPoints(D)), D);
}
