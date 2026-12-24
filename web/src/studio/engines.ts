/** The engines that can compute the numbers. The page shows one at a time. */

import { DESIGN_METHODS, GIVEN_METHODS, type MethodKey } from "./methodFacts";

interface EngineFacts {
  title: string;
  /** A method that is not here is left out. It never moves to another engine. */
  methods: readonly MethodKey[];
}

export const ENGINES = {
  jax: { title: "JAX", methods: [...DESIGN_METHODS, ...GIVEN_METHODS] },
} satisfies Record<string, EngineFacts>;

export type EngineKey = keyof typeof ENGINES;
