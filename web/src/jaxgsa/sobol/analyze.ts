import { numpy as np } from "@jax-js/jax";

export interface AnalyzeSobolOptions {
  /** Second-order indices (S2) are not ported yet; must be false (default). */
  calcSecondOrder?: boolean;
  /**
   * Optional sanity check against the base_n implied by `y.length / (D + 2)`.
   * When omitted, base_n is derived from the expanded row count.
   */
  baseN?: number;
  /**
   * When given, `y` holds one output per unique design row and is gathered
   * into the expanded Saltelli layout via `expanded_to_unique[i]` (mirrors
   * `expand_outputs` / `np.take(Y, expanded_to_unique, axis=0)`).
   */
  expandedToUnique?: Int32Array;
}

export interface SobolIndices {
  S1: Float64Array;
  ST: Float64Array;
}

/**
 * `_pooled_inv_var` from src/jaxgsa/sobol/_estimators.py: `1 / Var(concat(A, B))`
 * with ddof=0, or NaN when the pooled variance is not above zero. The caller
 * has already returned NaN when A and B are all one value, so the exact test
 * does not run on ordinary data. Centering before squaring avoids catastrophic
 * cancellation for large-magnitude outputs. `A` and `B` are consumed.
 */
function pooledInvVar(A: np.Array, B: np.Array, checkConstant: boolean): np.Array {
  const N = A.shape[0];
  let constant: np.Array | null = null;

  if (checkConstant) {
    const head = A.ref.slice(0);

    constant = np.logicalAnd(
      np.all(np.equal(A.ref, head.ref), 0),
      np.all(np.equal(B.ref, head), 0),
    );
  }

  const pooledMean = np.divide(
    np.add(np.mean(A.ref, 0), np.mean(B.ref, 0)),
    2,
  );

  const A_c = np.subtract(A, pooledMean.ref); // A consumed
  const B_c = np.subtract(B, pooledMean); // B + pooledMean consumed

  const pooledVar = np.divide(
    np.add(np.sum(np.square(A_c), 0), np.sum(np.square(B_c), 0)), // A_c, B_c consumed
    2 * N,
  );

  const positive = np.greater(pooledVar.ref, 0);
  const usable = constant === null ? positive : np.logicalAnd(positive, np.logicalNot(constant));

  return np.where(
    usable.ref,
    np.divide(1, np.where(usable, pooledVar, 1)),
    np.nan,
  );
}

/**
 * Port of `jaxgsa.sobol.analyze` for scalar (1-D) outputs with the default
 * `saltelli-jansen` estimator, first/total order only. The whole pipeline
 * runs in float64 in jax-js `np` on the wasm device, mirroring
 * `_standardize_outputs`, `_separate_output_values`, `_mauntz_kucherenko`
 * (S1) and `_jansen` (ST) exactly:
 *
 *   Y_std = (Y - mean(Y)) / std(Y)                 over the sample axis
 *   grouped = Y_std.reshape(base_n, D + 2)         step = D + 2
 *   A = grouped[:, 0];  B = grouped[:, -1];  AB = grouped[:, 1 : D + 1]
 *   S1 = mean(B[:, None] * (AB - A[:, None])) * inv_var
 *   ST = 0.5 * mean((A[:, None] - AB)**2) * inv_var
 *   inv_var = 1 / pooled var over concat(A, B), NaN when zero
 *
 * Every input array is consumed (moved in); the returned Float64Arrays own
 * fresh host memory.
 */
export function analyzeSobol(
  y: Float64Array | number[],
  nParams: number,
  options: AnalyzeSobolOptions = {},
): SobolIndices {
  const calcSecondOrder = options.calcSecondOrder ?? false;

  if (calcSecondOrder) {
    throw new Error(
      "jaxgsa.sobol.analyze: calcSecondOrder=true is not supported yet " +
        "(the S2 estimator needs the BA blocks and is not ported)",
    );
  }

  const D = nParams;
  const step = D + 2;
  const host = y instanceof Float64Array ? y : Float64Array.from(y);
  const map = options.expandedToUnique;
  const nExpanded = map ? map.length : host.length;
  const baseN = nExpanded / step;

  if (!Number.isInteger(baseN)) {
    throw new Error(
      `jaxgsa.sobol.analyze: n_expanded=${nExpanded} is not a multiple of the ` +
        `Saltelli group size step=${step}; the design cannot be split into ` +
        `whole groups (base_n = n_expanded / step = ${nExpanded} / ${step})`,
    );
  }

  if (options.baseN !== undefined && options.baseN !== baseN) {
    throw new Error(
      `jaxgsa.sobol.analyze: baseN=${options.baseN} does not match the ` +
        `derived base_n=${baseN} (n_expanded / step)`,
    );
  }

  // The exact constant tests run on the host, so ordinary data pays no device
  // scan. A constant output, or equal A and B rows, has no value.
  let yConstant = nExpanded > 0;
  let pooledConstant = nExpanded > 0 && baseN > 0;
  let maxAbs = 0;
  let abMin = Infinity;
  let abMax = -Infinity;

  if (nExpanded > 0) {
    const first = map ? host[map[0]] : host[0];

    if (first === undefined) {
      yConstant = false;
      pooledConstant = false;
    }

    for (let i = 0; i < baseN; i++) {
      const base = i * step;
      const a = map ? host[map[base]] : host[base];
      const b = map ? host[map[base + D + 1]] : host[base + D + 1];

      if (a !== first || b !== first) {
        yConstant = false;
        pooledConstant = false;
      }

      if (a < abMin) abMin = a;

      if (a > abMax) abMax = a;

      if (b < abMin) abMin = b;

      if (b > abMax) abMax = b;

      const sizeA = a < 0 ? -a : a;
      const sizeB = b < 0 ? -b : b;

      if (sizeA > maxAbs) maxAbs = sizeA;

      if (sizeB > maxAbs) maxAbs = sizeB;

      for (let j = 1; j <= D; j++) {
        const v = map ? host[map[base + j]] : host[base + j];

        if (v !== first) yConstant = false;
        const size = v < 0 ? -v : v;

        if (size > maxAbs) maxAbs = size;
      }
    }
  }

  if (yConstant || pooledConstant) {
    return { S1: new Float64Array(D).fill(NaN), ST: new Float64Array(D).fill(NaN) };
  }

  // Standardization can collapse A and B to one value when a huge row makes
  // the spread of A and B tiny next to the largest output. Only then is the
  // device exact test needed.
  const abSpread = abMax - abMin;
  const checkConstant = abSpread > 0 && maxAbs > 1e12 * abSpread;

  // SAFETY: the caller supplies the scalar output as a host float64 buffer.
  let expanded = np.array(host as Float64Array<ArrayBuffer>, { dtype: np.float64 }); // (n_expanded,)

  if (map !== undefined) {
    // SAFETY: the sampler's expandedToUnique map is an Int32Array of row indices.
    const idx = np.array(map as Int32Array<ArrayBuffer>, {
      dtype: np.int32,
    });

    expanded = np.take(expanded, idx, 0);
  }

  // _standardize_outputs: (Y - mean) / std over the sample axis (ddof=0),
  // with zero std replaced by 1 so constant slices stay all-zero (NaN-free).
  const yMean = np.mean(expanded.ref, 0);
  const yStd = np.std(expanded.ref, 0);
  const safeScale = np.where(np.equal(yStd.ref, 0), 1, yStd); // yStd consumed
  const Ystd = np.divide(np.subtract(expanded, yMean), safeScale); // expanded, yMean, safeScale consumed

  // _separate_output_values: reshape (base_n, step) then slice.
  const grouped = np.reshape(Ystd, [baseN, step]); // Ystd consumed
  const A = grouped.ref.slice([], 0); // (N,)
  const B = grouped.ref.slice([], -1); // (N,)
  const AB = grouped.slice([], [1, D + 1]); // (N, D)  (grouped consumed)

  // _saltelli_jansen: _mauntz_kucherenko S1 + _jansen ST. The Python
  // composition computes the identical pooled inv_var twice; one call is
  // bit-identical, and it avoids leaking A and B (which the double .ref
  // call would leave at refcount 1).
  // Compute the squared-difference means from reductions and matrix-vector
  // products. This keeps the estimator from materialising one temporary
  // (N, D) product per first/total-order numerator.
  const sumA2 = np.sum(np.square(A.ref), 0);

  const bTimesAB = np.reshape(
    np.matmul(np.reshape(B.ref, [1, baseN]), AB.ref),
    [D],
  );

  const bTimesA = np.reshape(
    np.matmul(np.reshape(B.ref, [1, baseN]), np.reshape(A.ref, [baseN, 1])),
    [1],
  );

  const aTimesAB = np.reshape(
    np.matmul(np.reshape(A.ref, [1, baseN]), AB.ref),
    [D],
  );

  const sumAB2 = np.sum(np.square(AB), 0);

  const meanAMinusAB2 = np.divide(
    np.subtract(np.add(sumA2, sumAB2), np.multiply(2, aTimesAB)),
    baseN,
  );

  const invVar = pooledInvVar(A, B, checkConstant); // consumes A, B

  // Saltelli-Jansen uses the optimized Mauntz-Kucherenko first-order
  // cross-moment, while Jansen's squared-difference form supplies ST.
  const S1 = np.multiply(
    np.divide(np.subtract(bTimesAB, bTimesA), baseN),
    invVar.ref,
  );

  const ST = np.multiply(np.multiply(0.5, meanAMinusAB2), invVar);

  return {
    // SAFETY: jax-js dataSync returns float64 host buffers for the float64 estimator outputs.
    S1: S1.dataSync() as Float64Array,
    // SAFETY: jax-js dataSync returns float64 host buffers for the float64 estimator outputs.
    ST: ST.dataSync() as Float64Array,
  };
}
