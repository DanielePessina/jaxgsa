/** Intervals of the Morris measures. A resample draws whole trajectories. */

import { bootstrap, type BootstrapOptions, type Intervals } from "../bootstrap";
import type { MorrisDesign } from "./sample";

export function bootstrapMorris(design: MorrisDesign, y: Float64Array, options: BootstrapOptions): Intervals<"mu" | "mu_star" | "sigma"> {
  const { nTrajectories: r, nParams: D, expandedToUnique: at } = design;
  const effects = Float64Array.from(design.eeDelta, (delta, i) => (y[at[design.eeIdxAfter[i]]] - y[at[design.eeIdxBefore[i]]]) / delta);
  let needsScale = false;

  for (const e of effects) {
    if (Math.abs(e) > 2 ** 384) {
      needsScale = true;
      break;
    }
  }

  return bootstrap(["mu", "mu_star", "sigma"], r, D, options, (rows) => {
    const mu = new Float64Array(D);
    const mu_star = new Float64Array(D);
    const sigma = new Float64Array(D);

    if (!needsScale) {
      for (const t of rows) {
        for (let d = 0; d < D; d++) {
          const e = effects[t * D + d];

          mu[d] += e / r;
          mu_star[d] += Math.abs(e) / r;
        }
      }

      for (const t of rows) {
        for (let d = 0; d < D; d++) sigma[d] += (effects[t * D + d] - mu[d]) ** 2;
      }

      for (let d = 0; d < D; d++) sigma[d] = Math.sqrt(sigma[d] / (r - 1));

      return { mu, mu_star, sigma };
    }

    const scales = new Float64Array(D);

    for (let d = 0; d < D; d++) {
      let most = 0;

      for (const t of rows) {
        const size = Math.abs(effects[t * D + d]);

        if (size > most && size < Infinity) most = size;
      }

      scales[d] = most > 2 ** 384 ? 2 ** -640 : 1;
    }

    for (const t of rows) {
      for (let d = 0; d < D; d++) {
        const e = effects[t * D + d] * scales[d];

        mu[d] += e / r;
        mu_star[d] += Math.abs(e) / r;
      }
    }

    for (const t of rows) {
      for (let d = 0; d < D; d++) {
        const e = effects[t * D + d] * scales[d];

        sigma[d] += (e - mu[d]) ** 2;
      }
    }

    for (let d = 0; d < D; d++) {
      mu[d] /= scales[d];
      mu_star[d] /= scales[d];
      sigma[d] = Math.sqrt(sigma[d] / (r - 1)) / scales[d];
    }

    return { mu, mu_star, sigma };
  });
}
