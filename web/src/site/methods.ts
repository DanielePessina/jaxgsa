/**
 * Method metadata for the UI: two-sentence descriptions (grounded in the
 * jaxgsa README method table) plus the small classified config surface each
 * method exposes.
 */

import type { DesignMethod, GivenDataMethod } from "./engine";

/** Methods exposed in the UI. All compute routes exist in the WASM ports;
 * kucherenko was added alongside the others. */
export type MethodKey =
  | "sobol"
  | "morris"
  | "kucherenko"
  | "efast"
  | "pce"
  | "shapley"
  | "borgonovo"
  | "pawn";

export interface MethodMeta {
  name: string;
  tag: string;
  blurb: string;
  /** The X layout this estimator is intended to consume in the studio. */
  input: { kind: "dedicated"; design: DesignMethod } | { kind: "given" };
}

export const DESIGN_METHOD_META: Record<DesignMethod, MethodMeta> = {
  sobol: {
    name: "sobol",
    tag: "Saltelli design · S1, ST",
    input: { kind: "dedicated", design: "sobol" },
    blurb:
      "Estimate each input's share of output variation alone (S1) and with interactions (ST). " +
      "Needs model runs at the inputs generated here.",
  },
  kucherenko: {
    name: "kucherenko",
    tag: "conditional-copula design · S1, ST",
    input: { kind: "dedicated", design: "kucherenko" },
    blurb:
      "Variance decomposition (S1, ST) on a purpose-built conditional-copula design — the dedicated-design alternative to Saltelli. " +
      "The browser version samples independent inputs only. For independent inputs, sobol estimates the same indices from fewer runs.",
  },
  morris: {
    name: "morris",
    tag: "trajectory screening · mu, mu*, sigma",
    input: { kind: "dedicated", design: "morris" },
    blurb:
      "Measure the average change in the output when one input moves. Needs model runs along the paths generated here. " +
      "Mu-star ranks overall influence; sigma suggests interactions or nonlinear effects.",
  },
  efast: {
    name: "efast",
    tag: "Fourier design · S1, ST",
    input: { kind: "dedicated", design: "efast" },
    blurb:
      "Estimate S1 and ST from a deterministic sinusoidal search-curve design. " +
      "No bootstrap by design — rerun with different phases to gauge stability.",
  },
};

export const GIVEN_METHOD_META: Record<GivenDataMethod, MethodMeta> = {
  pce: {
    name: "pce",
    tag: "polynomial chaos · S1, ST",
    input: { kind: "given" },
    blurb:
      "Fit a polynomial approximation to model runs you already have, then estimate S1 and ST. " +
      "The indices describe the fit, so the result card shows how well it matches your runs.",
  },
  shapley: {
    name: "shapley",
    tag: "PCE-based · Sh",
    input: { kind: "given" },
    blurb:
      "Allocate the fitted model's output variation across inputs, including interactions. " +
      "The shares sum to one. They describe the PCE fit, which the result card reports.",
  },
  borgonovo: {
    name: "borgonovo",
    tag: "moment-independent · delta",
    input: { kind: "given" },
    blurb:
      "Measure how much fixing a parameter shifts the whole output distribution, " +
      "not just its variance. Needs any set of model runs.",
  },
  pawn: {
    name: "pawn",
    tag: "distribution screening · KS",
    input: { kind: "given" },
    blurb:
      "Compare each parameter's conditioned output distributions with the overall one " +
      "by the Kolmogorov-Smirnov distance. Needs any set of model runs.",
  },
};

export const METHOD_META: Record<MethodKey, MethodMeta> = {
  ...DESIGN_METHOD_META,
  ...GIVEN_METHOD_META,
};

export const ALL_METHODS: MethodKey[] = [
  "sobol",
  "morris",
  "kucherenko",
  "efast",
  "pce",
  "shapley",
  "borgonovo",
  "pawn",
];
