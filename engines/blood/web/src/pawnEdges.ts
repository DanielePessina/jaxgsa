/**
 * The edges of PAWN's equal-width classes on [0, 1], shared by both engines.
 *
 * The interior edges are the correctly rounded quotients `k / nClasses`
 * lowered by one ulp. The unit map multiplies by the reciprocal width, so an
 * input on an edge can land one ulp below the quotient, and would go to the
 * class below without the lower edge. Port of `src/jaxgsa/pawn/_edges.py`.
 */

const view = new DataView(new ArrayBuffer(8));

/** The next float64 below `x` (toward -Infinity). */
function nextDown(x: number): number {
  if (Number.isNaN(x) || x === -Infinity) return x;

  if (x === 0) return -Number.MIN_VALUE;

  if (x === Infinity) return Number.MAX_VALUE;

  view.setFloat64(0, x);
  const high = view.getUint32(0);
  const low = view.getUint32(4);

  if (x > 0) {
    view.setUint32(0, low === 0 ? high - 1 : high);
    view.setUint32(4, low === 0 ? 0xffffffff : low - 1);
  } else {
    view.setUint32(0, low === 0xffffffff ? high + 1 : high);
    view.setUint32(4, low === 0xffffffff ? 0 : low + 1);
  }

  return view.getFloat64(0);
}

/** The `nClasses + 1` edges of equal-width classes on `[0, 1]`. */
export function classEdges(nClasses: number): Float64Array {
  const edges = new Float64Array(nClasses + 1);

  for (let k = 0; k <= nClasses; k++) edges[k] = k / nClasses;

  for (let k = 1; k < nClasses; k++) edges[k] = nextDown(edges[k]);

  return edges;
}

/** The class of `u` in `[0, 1]`: the largest `k` whose lower edge is not above `u`. */
export function classOf(edges: Float64Array, u: number, nClasses: number): number {
  let low = 0;
  let high = edges.length;

  while (low < high) {
    const mid = (low + high) >> 1;

    if (edges[mid] <= u) low = mid + 1;
    else high = mid;
  }

  return Math.min(Math.max(low - 1, 0), nClasses - 1);
}
