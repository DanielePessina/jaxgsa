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
  /** Work of the many refits behind an interval per second. */
  refitSpeed: number;
  /** Seconds per resample, row and input. */
  drawCost: { borgonovo: number; pawn: number; optimal_transport: number; rank: number; design: number };
  /** Several outputs in optimal transport: seconds per input and squared row, and the rows at which that doubles. */
  joint: { cost: number; doubles: number };
  /** HSIC: seconds per input and row, and per input and squared row. */
  hsic: { row: number; pair: number };
  /** HDMR: work per second, and the rows that the engine needs for each pair of inputs. */
  hdmr: { speed: number; pairRows: number };
  /** VKOGA: work of the search per second, and what the solves for the ridges cost next to the rest. */
  vkoga: { speed: number; solve: number };
}

/** Work that is expected to take longer is not offered. */
export const MAX_SECONDS = 600;

/** Work that is expected to need more memory is not offered. A browser gives one calculation at most 4 GB. */
export const MAX_BYTES = 2e9;

export const ENGINES = {
  jax: { title: "JAX", methods: [...DESIGN_METHODS, ...GIVEN_METHODS], fitSpeed: 6.5e8, sharesFit: false, refitSpeed: 1.05e9, drawCost: { borgonovo: 2.3e-7, pawn: 5e-8, optimal_transport: 6e-8, rank: 2e-8, design: 4e-9 }, joint: { cost: 2.5e-7, doubles: 4000 }, hsic: { row: 8.6e-5, pair: 2.2e-8 }, hdmr: { speed: 2.4e9, pairRows: 0 }, vkoga: { speed: 1.55e7, solve: 1.4 } },
  rust: { title: "Rust", methods: [...DESIGN_METHODS, ...GIVEN_METHODS], fitSpeed: 4e9, sharesFit: true, refitSpeed: 1.3e10, drawCost: { borgonovo: 5e-8, pawn: 6e-9, optimal_transport: 3.5e-8, rank: 1.6e-8, design: 4e-9 }, joint: { cost: 5e-8, doubles: 8000 }, hsic: { row: 8e-6, pair: 7.1e-9 }, hdmr: { speed: 1.3e10, pairRows: 25 }, vkoga: { speed: 5.1e7, solve: 3.2 } },
} satisfies Record<string, EngineFacts>;

export type EngineKey = keyof typeof ENGINES;
