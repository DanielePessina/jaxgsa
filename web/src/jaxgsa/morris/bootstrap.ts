/** Intervals of the Morris measures. A resample draws whole trajectories. */

import { bootstrap, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { MorrisDesign } from "./sample";

export function bootstrapMorris(design: MorrisDesign, y: Float64Array, options: BootstrapOptions): Intervals<"mu" | "mu_star" | "sigma"> {
  const { nTrajectories: r, nParams: D, expandedToUnique: at } = design;
  const effects = Float64Array.from(design.eeDelta, (delta, i) => (y[at[design.eeIdxAfter[i]]] - y[at[design.eeIdxBefore[i]]]) / delta);

  return bootstrap(["mu", "mu_star", "sigma"], r, D, options, (rows) => {
    const mu = new Float64Array(D);
    const mu_star = new Float64Array(D);
    const sigma = new Float64Array(D);

    for (const t of rows) {
      for (let d = 0; d < D; d++) {
        mu[d] += effects[t * D + d] / r;
        mu_star[d] += Math.abs(effects[t * D + d]) / r;
      }
    }

    for (const t of rows) for (let d = 0; d < D; d++) sigma[d] += (effects[t * D + d] - mu[d]) ** 2;

    for (let d = 0; d < D; d++) sigma[d] = Math.sqrt(sigma[d] / (r - 1));

    return { mu, mu_star, sigma };
  });
}
