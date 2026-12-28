/** What each method measures and needs. Facts only: the studio gives no advice. */

import type { DesignKind, DesignMethod, GivenDataMethod, ResultSlice } from "@/site/model";

import { listText } from "./text";

export type MethodKey = DesignMethod | GivenDataMethod;

export const DESIGN_METHODS = ["sobol", "morris", "kucherenko", "efast"] as const satisfies readonly DesignMethod[];

/** Everything the studio can plan. A random sample is not for one method. */
export const DESIGNS = ["random", ...DESIGN_METHODS] as const satisfies readonly DesignKind[];

export const GIVEN_METHODS = ["pce", "shapley", "hdmr", "vkoga", "rank", "borgonovo", "pawn", "optimal_transport", "hsic"] as const satisfies readonly GivenDataMethod[];

export const isGiven = (method: MethodKey): method is GivenDataMethod => GIVEN_METHODS.some((m) => m === method);

/** Off until the user turns them on. */
export const START_OFF: ReadonlySet<MethodKey> = new Set(["hdmr", "vkoga", "rank", "hsic"]);

/** eFAST has nothing to resample. HSIC has a permutation test in place of an interval. */
export const NO_INTERVALS: ReadonlySet<MethodKey> = new Set(["efast", "hsic"]);

/** Every resample is a new fit, so the intervals always wait for a click. */
export const INTERVALS_ON_CLICK: ReadonlySet<MethodKey> = new Set(["vkoga"]);

interface MethodFacts {
  title: string;
  /** Works only on the runs of its own sampling design. */
  ownRuns: boolean;
  /** Key of the index that ranks the inputs. */
  main: string;
  /** How the page writes that index. */
  symbol: string;
  measures: string;
  needs: string;
  /** How to read the numbers. */
  reading: string;
  /** What the interval does not tell, for the methods where that is easy to miss. */
  interval?: string;
  docs: string;
}

const DOCS = "https://danielepessina.github.io/jaxgsa/guide/methods/";

const SHARES = "S1 is the share of output variation from one input alone. ST also counts its interactions with other inputs. The difference is the part from interactions.";

export const METHOD_FACTS = {
  sobol: {
    title: "Sobol",
    ownRuns: true,
    main: "ST",
    symbol: "ST",
    measures: "Share of output variation from each input, alone (S1) and with interactions (ST).",
    needs: "Runs from a Sobol sampling design (Saltelli column-swap scheme), made here or elsewhere. Uses the outputs only, not your ranges. Assumes independent inputs.",
    reading: `${SHARES} With few runs, S1 can land above ST or below 0. More runs make both steadier.`,
    docs: `${DOCS}sobol`,
  },
  morris: {
    title: "Morris",
    ownRuns: true,
    main: "mu_star",
    symbol: "mu*",
    measures: "Average size of the output change when one input moves (mu*), and how uneven it is (sigma).",
    needs: "Runs from a Morris sampling design.",
    reading: "mu* is the average size of the effect, in units of the output. mu keeps the sign. A sigma that is large next to mu* means that the effect changes with the other inputs or is curved.",
    docs: `${DOCS}morris`,
  },
  kucherenko: {
    title: "Kucherenko",
    ownRuns: true,
    main: "ST",
    symbol: "ST",
    measures: "Shares of output variation (S1, ST) from a conditional design.",
    needs: "Runs from a Kucherenko sampling design. The studio samples independent inputs only.",
    reading: SHARES,
    docs: `${DOCS}kucherenko`,
  },
  efast: {
    title: "eFAST",
    ownRuns: true,
    main: "ST",
    symbol: "ST",
    measures: "Shares of output variation (S1, ST), read from sine-wave sweeps of each input.",
    needs: "Runs from an eFAST sampling design, made here or elsewhere.",
    reading: SHARES,
    docs: `${DOCS}efast`,
  },
  pce: {
    title: "PCE",
    ownRuns: false,
    main: "ST",
    symbol: "ST",
    measures: "Shares of output variation (S1, ST) from a polynomial fitted to your rows.",
    needs: "A random sample. Uses your ranges. Assumes independent inputs.",
    reading: `${SHARES} The numbers describe the fitted polynomial, so read them together with the fit.`,
    interval: "The interval shows how much the numbers depend on your rows. It does not show how well the polynomial fits.",
    docs: `${DOCS}pce`,
  },
  shapley: {
    title: "Shapley",
    ownRuns: false,
    main: "Sh",
    symbol: "Sh",
    measures: "Output variation split between the inputs, so that the shares add up to 1.",
    needs: "A random sample. Uses your ranges and the same fit as PCE. Assumes independent inputs.",
    reading: "Sh is the share of each input. Interactions are split evenly between the inputs that take part. The numbers describe the fitted polynomial.",
    interval: "The interval shows how much the numbers depend on your rows. It does not show how well the polynomial fits.",
    docs: `${DOCS}shapley`,
  },
  hdmr: {
    title: "HDMR",
    ownRuns: false,
    main: "ST",
    symbol: "ST",
    measures: "Shares of output variation (S1, ST) from a curve for each input and a surface for each pair of inputs, fitted to your rows.",
    needs: "A random sample. Uses your ranges.",
    reading: `${SHARES} HDMR sees interactions of two inputs, not of three or more. The numbers describe the fitted curves and surfaces, so read them together with the fit. When inputs move together, ST also counts what they share. It is then not a Sobol total and can fall below 0.`,
    interval: "The interval shows how much the numbers depend on your rows. It does not show how well the curves and surfaces fit.",
    docs: `${DOCS}hdmr`,
  },
  vkoga: {
    title: "VKOGA",
    ownRuns: false,
    main: "ST",
    symbol: "ST",
    measures: "Shares of output variation (S1, ST) from a smooth surface made of many bumps, fitted to your rows.",
    needs: "A random sample. Uses your ranges. Assumes independent inputs in the studio.",
    reading: `${SHARES} The numbers describe the fitted surface, so read them together with the fit.`,
    interval: "The interval shows how much the numbers depend on your rows. It does not show how well the surface fits.",
    docs: `${DOCS}vkoga`,
  },
  rank: {
    title: "Rank",
    ownRuns: false,
    main: "S1",
    symbol: "S1",
    measures: "Share of output variation from each input alone (S1), read from the order of your rows.",
    needs: "A random sample. Does not use your ranges.",
    reading: "S1 is the share of output variation from one input alone. It does not see interactions, so an input that acts only together with others gets about 0. Noise can push S1 a little below 0. When inputs move together, S1 also counts what an input shares with the others.",
    interval: "The interval comes from tables with 80% of your rows each, drawn without repeats. It also covers a correction for a small error of the method that shrinks with more rows.",
    docs: `${DOCS}rank`,
  },
  borgonovo: {
    title: "Borgonovo",
    ownRuns: false,
    main: "delta",
    symbol: "delta",
    measures: "How much the whole output distribution moves when an input is fixed (delta).",
    needs: "A random sample. Does not use your ranges.",
    reading: "delta is 0 when fixing the input changes nothing, and grows as the output distribution moves further. S1 is the share of output variation from the input alone.",
    interval: "Repeated rows push delta up in the resamples, so an interval can lie above its value.",
    docs: `${DOCS}borgonovo`,
  },
  pawn: {
    title: "PAWN",
    ownRuns: false,
    main: "pawn",
    symbol: "PAWN",
    measures: "Largest gap between the output distributions with an input fixed and not fixed.",
    needs: "A random sample. Uses your ranges.",
    reading: "PAWN is between 0 and 1. 0 means that fixing the input changes nothing.",
    interval: "The interval covers the noise only. It does not correct PAWN, which is too high when there are few rows.",
    docs: `${DOCS}pawn`,
  },
  optimal_transport: {
    title: "Optimal transport",
    ownRuns: false,
    main: "ot",
    symbol: "ot",
    measures: "How far the output distribution moves when an input is fixed (ot), split into a shift of the mean (advective) and a change of the spread or the shape (diffusive).",
    needs: "A random sample. Does not use your ranges.",
    reading: "ot is between 0 and 1. 0 means that fixing the input changes nothing, and 1 that the input alone sets the output. ot is the sum of advective and diffusive. S1 is the share of output variation from the input alone, and advective is half of it. The noise floor is the ot of an input without any effect at this number of rows.",
    interval: "The interval covers the noise only. It does not correct ot, which is too high when there are few rows.",
    docs: `${DOCS}optimal-transport`,
  },
  hsic: {
    title: "HSIC",
    ownRuns: false,
    main: "R2",
    symbol: "R2",
    measures: "How strongly the output depends on each input, in any form (R2), with a test for no dependence (p).",
    needs: "A random sample.",
    reading: "R2 is between 0 and 1. It is not a share, so the values of the inputs do not add up to 1. T is the part of the dependence on all inputs together that is lost without this input. p comes from 200 random orders of the output. It is the share of these orders, with your own order counted in, that reach the same dependence. A small p means that chance alone rarely gives this R2.",
    interval: "HSIC has no interval, because repeated rows would raise the index. The p-value takes its place.",
    docs: `${DOCS}hsic`,
  },
} satisfies Record<MethodKey, MethodFacts>;

export function isMethodKey(method: string): method is MethodKey {
  return Object.hasOwn(METHOD_FACTS, method);
}

export function factsOf(method: string): MethodFacts | null {
  return isMethodKey(method) ? METHOD_FACTS[method] : null;
}

/** The methods as the page groups them: by what they answer. */
export const METHOD_GROUPS = [
  ["Share of variation", ["pce", "shapley", "hdmr", "vkoga", "rank", "sobol", "kucherenko", "efast"]],
  ["Change of distribution", ["borgonovo", "pawn", "optimal_transport"]],
  ["Size of change", ["morris"]],
  ["Dependence", ["hsic"]],
] as const satisfies readonly (readonly [string, readonly MethodKey[]])[];

/** "random sample" or "Sobol design". */
export const designName = (kind: DesignKind) => (kind === "random" ? "random sample" : `${METHOD_FACTS[kind].title} design`);

/** The name of a table that the studio planned. */
export const designTitle = (kind: DesignKind) => (kind === "random" ? "Random sample" : `${METHOD_FACTS[kind].title} sampling design`);

const GIVEN_TITLES = GIVEN_METHODS.map((m) => METHOD_FACTS[m].title);

/** What each design is for, and which methods can use its runs. */
export const DESIGN_USE = {
  random: `Independent draws, for ${listText(GIVEN_TITLES)}.`,
  sobol: "Share of variation. The methods for a random sample use its A and B rows.",
  morris: "Size of change. For Morris only.",
  kucherenko: "Share of variation. The methods for a random sample use its first block.",
  efast: "Share of variation. For eFAST only.",
} satisfies Record<DesignKind, string>;

/** The index of a result that ranks the inputs. */
export const mainColumn = (method: string, { columns }: ResultSlice) => columns.find((c) => c.key === factsOf(method)?.main) ?? columns[0];
