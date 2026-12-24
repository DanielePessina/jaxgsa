/** The engines that can compute the numbers. The page shows one at a time. */

import { DESIGN_METHODS, GIVEN_METHODS, type MethodKey } from "./methodFacts";

interface EngineFacts {
  title: string;
  /** A method that is not here is left out. It never moves to another engine. */
  methods: readonly MethodKey[];
  /** Work of a polynomial fit per second, for the estimate in `useAnalyses.ts`. */
  fitSpeed: number;
  /** All outputs together cost about one fit, so they are not cut into parts. */
  sharesFit: boolean;
}

export const ENGINES = {
  jax: { title: "JAX", methods: [...DESIGN_METHODS, ...GIVEN_METHODS], fitSpeed: 6.5e8, sharesFit: false },
  blood: { title: "Blood", methods: [...DESIGN_METHODS, ...GIVEN_METHODS], fitSpeed: 3.5e9, sharesFit: true },
} satisfies Record<string, EngineFacts>;

export type EngineKey = keyof typeof ENGINES;
