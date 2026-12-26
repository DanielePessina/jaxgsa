/** Two published models with a field as output. Written from the formulas in the papers. */

/**
 * Two spills in a channel, Bliznyuk et al. (2008). It gives the scaled
 * concentration, sqrt(4 pi) times C, at place `s` and time `t`.
 * `x` holds M, D, L and tau.
 */
export function spill([M, D, L, tau]: readonly number[], s: number, t: number): number {
  const from = (place: number, age: number) => (age > 0 ? (M / Math.sqrt(D * age)) * Math.exp(-((s - place) ** 2) / (4 * D * age)) : 0);

  return from(0, t) + from(L, t - tau);
}

/** Height times a bell curve. A height of 0 also has the width 0, so it gives 0. */
const bell = (height: number, factor: number, distance: number, width: number) =>
  height === 0 ? 0 : height * factor * Math.exp(-(distance ** 2) / (width * height ** 2));

/** The Campbell2D function, Marrel et al. (2011), equation 6, at the point (z1, z2) of the map. */
export function campbell2d([x1, x2, x3, x4, x5, x6, x7, x8]: readonly number[], z1: number, z2: number): number {
  return (
    bell(x1, 1, 0.8 * z1 + 0.2 * z2 - 10 * x2, 60) +
    (x2 + x4) * Math.exp(((0.5 * z1 + 0.5 * z2) * x1) / 500) +
    bell(x5, x3 - 2, 0.4 * z1 + 0.6 * z2 - 20 * x6, 40) +
    (x6 + x8) * Math.exp(((0.3 * z1 + 0.7 * z2) * x7) / 250)
  );
}
