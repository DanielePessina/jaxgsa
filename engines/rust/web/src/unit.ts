/** The inputs on the unit interval, through the distribution of each. The JAX engine of the studio uses it too. */

type Marginal =
  | { kind: "uniform"; low: number; high: number }
  | { kind: "gaussian"; mean: number; variance: number; low?: number; high?: number }
  | { kind: "categorical"; probs: number[] };

/** The standard normal distribution function, to rounding: a series near 0, a continued fraction outside. */
export function normalCdf(z: number): number {
  const a = Math.abs(z);

  if (!(a < Infinity)) return Number.isNaN(z) ? NaN : z > 0 ? 1 : 0;
  const density = Math.exp(-0.5 * a * a) / Math.sqrt(2 * Math.PI);
  let upper: number;

  if (a < 3) {
    let [term, sum] = [a, a];

    for (let k = 3; term > 1e-17 * sum; k += 2) {
      term *= (a * a) / k;
      sum += term;
    }

    upper = 0.5 - density * sum;
  } else {
    let tail = a;

    for (let k = 100; k > 0; k--) tail = a + k / tail;
    upper = density / tail;
  }

  return z > 0 ? 1 - upper : upper;
}

/** The share of the distribution below a value. A value outside the limits gives a number outside 0 to 1. */
export function shareOf(spec: Marginal): (v: number) => number {
  if (spec.kind === "categorical") throw new Error("categorical inputs are not supported");

  if (spec.kind === "uniform") {
    const scale = 1 / (spec.high - spec.low);

    return (v) => (v - spec.low) * scale;
  }

  const std = Math.sqrt(spec.variance);
  const [low, high] = [((spec.low ?? -Infinity) - spec.mean) / std, ((spec.high ?? Infinity) - spec.mean) / std];
  // In the upper tail, the distance from the other side keeps the digits.
  const [from, to, side] = low > 0 ? [-high, -low, -1] : [low, high, 1];
  const [below, range] = [normalCdf(from), normalCdf(to) - normalCdf(from)];

  return (v) => {
    const share = (normalCdf((side * (v - spec.mean)) / std) - below) / range;

    return side > 0 ? share : 1 - share;
  };
}

/** Column `k` of the rows of `x` on the unit interval. A normal input stays clear of 0 and 1, as in jaxgsa. */
export function unitColumn(spec: Marginal, x: ArrayLike<number>, d: number, k: number): Float64Array {
  const share = shareOf(spec);
  const out = new Float64Array(x.length / d);

  for (let i = 0; i < out.length; i++) {
    const u = share(x[i * d + k]);
    out[i] = spec.kind === "gaussian" && u >= 0 && u <= 1 ? Math.min(1 - 1e-12, Math.max(1e-12, u)) : u;
  }

  return out;
}
