/** What each method measures and needs. Facts only: the studio gives no advice. */

import type { DesignMethod, GivenDataMethod } from "@/site/model";

export type MethodKey = DesignMethod | GivenDataMethod;

export const DESIGN_METHODS = ["sobol", "morris", "kucherenko", "efast"] as const satisfies readonly DesignMethod[];

export const GIVEN_METHODS = ["pce", "shapley", "borgonovo", "pawn"] as const satisfies readonly GivenDataMethod[];

interface MethodFacts {
  title: string;
  /** Works only on runs that the studio planned for it. */
  ownRuns: boolean;
  /** Key of the index that ranks the inputs. */
  main: string;
  /** How the page writes that index. */
  symbol: string;
  /** The same in a few words, for a heading. */
  brief: string;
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
    brief: "Share of variation, with interactions",
    measures: "Share of output variation from each input, alone (S1) and with interactions (ST).",
    needs: "Runs from a Sobol sampling design (Saltelli column-swap scheme).",
    reading: `${SHARES} With few runs, S1 can land above ST or below 0. More runs make both steadier.`,
    docs: `${DOCS}sobol`,
  },
  morris: {
    title: "Morris",
    ownRuns: true,
    main: "mu_star",
    symbol: "mu*",
    brief: "Average size of the effect",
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
    brief: "Share of variation, with interactions",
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
    brief: "Share of variation, with interactions",
    measures: "Shares of output variation (S1, ST), read from sine-wave sweeps of each input.",
    needs: "Runs from an eFAST sampling design.",
    reading: SHARES,
    docs: `${DOCS}efast`,
  },
  pce: {
    title: "PCE",
    ownRuns: false,
    main: "ST",
    symbol: "ST",
    brief: "Share of variation, with interactions",
    measures: "Shares of output variation (S1, ST) from a polynomial fitted to your rows.",
    needs: "Any set of rows. Uses your ranges. Assumes independent inputs.",
    reading: `${SHARES} The numbers describe the fitted polynomial, so read them together with the fit.`,
    interval: "The interval shows how much the numbers depend on your rows. It does not show how well the polynomial fits.",
    docs: `${DOCS}pce`,
  },
  shapley: {
    title: "Shapley",
    ownRuns: false,
    main: "Sh",
    symbol: "Sh",
    brief: "Variation, split between the inputs",
    measures: "Output variation split between the inputs, so that the shares add up to 1.",
    needs: "Any set of rows. Uses your ranges and the same fit as PCE. Assumes independent inputs.",
    reading: "Sh is the share of each input. Interactions are split evenly between the inputs that take part. The numbers describe the fitted polynomial.",
    interval: "The interval shows how much the numbers depend on your rows. It does not show how well the polynomial fits.",
    docs: `${DOCS}shapley`,
  },
  borgonovo: {
    title: "Borgonovo",
    ownRuns: false,
    main: "delta",
    symbol: "delta",
    brief: "Shift of the output distribution",
    measures: "How much the whole output distribution moves when an input is fixed (delta).",
    needs: "Any set of rows. Does not use your ranges.",
    reading: "delta is 0 when fixing the input changes nothing, and grows as the output distribution moves further. S1 is the share of output variation from the input alone.",
    interval: "Repeated rows push delta up in the resamples, so an interval can lie above its value.",
    docs: `${DOCS}borgonovo`,
  },
  pawn: {
    title: "PAWN",
    ownRuns: false,
    main: "pawn",
    symbol: "PAWN",
    brief: "Largest gap between output distributions",
    measures: "Largest gap between the output distributions with an input fixed and not fixed.",
    needs: "Any set of rows. Uses your ranges.",
    reading: "PAWN is between 0 and 1. 0 means that fixing the input changes nothing.",
    interval: "The interval covers the noise only. It does not correct PAWN, which is too high when there are few rows.",
    docs: `${DOCS}pawn`,
  },
} satisfies Record<MethodKey, MethodFacts>;

export function isMethodKey(method: string): method is MethodKey {
  return Object.hasOwn(METHOD_FACTS, method);
}

export function factsOf(method: string): MethodFacts | null {
  return isMethodKey(method) ? METHOD_FACTS[method] : null;
}
