/** The few matrix routines of the HDMR fit. A matrix is one array, row by row. */

/** The product of `length` numbers of `a` from `i` on with those of `b` from `j` on. */
export function dot(a: Float64Array, i: number, b: Float64Array, j: number, length: number): number {
  let [s0, s1, s2, s3] = [0, 0, 0, 0];
  let k = 0;

  // Four sums at a time are about twice as fast as one.
  for (; k + 3 < length; k += 4) {
    s0 += a[i + k] * b[j + k];
    s1 += a[i + k + 1] * b[j + k + 1];
    s2 += a[i + k + 2] * b[j + k + 2];
    s3 += a[i + k + 3] * b[j + k + 3];
  }

  for (; k < length; k++) s0 += a[i + k] * b[j + k];

  return s0 + s1 + s2 + s3;
}

/** Adds `R' R` to the lower half of `to`, for the first `rows` rows of `R`, each `size` long. */
export function addGram(r: Float64Array, rows: number, size: number, to: Float64Array): void {
  // Four rows at a time read and write `to` only once for all four.
  for (let i = 0; i < rows; i += 4) {
    const [a, b, c, d] = [0, 1, 2, 3].map((k) => (i + k < rows ? (i + k) * size : -1));

    for (let j = 0; j < size; j++) {
      const at = j * size;
      const [va, vb, vc, vd] = [r[a + j], b < 0 ? 0 : r[b + j], c < 0 ? 0 : r[c + j], d < 0 ? 0 : r[d + j]];
      // An absent row has the weight 0, so any row may stand in for it.
      const [rb, rc, rd] = [b < 0 ? a : b, c < 0 ? a : c, d < 0 ? a : d];

      for (let k = 0; k <= j; k++) to[at + k] += va * r[a + k] + vb * r[rb + k] + vc * r[rc + k] + vd * r[rd + k];
    }
  }
}

/** Replaces the lower half of `a` by its Cholesky factor. False when it is not positive definite. */
export function cholesky(a: Float64Array, size: number): boolean {
  for (let j = 0; j < size; j++) {
    for (let k = 0; k < j; k++) a[j * size + k] = (a[j * size + k] - dot(a, j * size, a, k * size, k)) / a[k * size + k];
    const left = a[j * size + j] - dot(a, j * size, a, j * size, j);

    if (!(left > 0)) return false;
    a[j * size + j] = Math.sqrt(left);
  }

  return true;
}

/** Solves `L L' c = b` in place, for the factor `L` of `cholesky`. */
export function solve(l: Float64Array, size: number, b: Float64Array): void {
  for (let i = 0; i < size; i++) b[i] = (b[i] - dot(l, i * size, b, 0, i)) / l[i * size + i];

  for (let i = size - 1; i >= 0; i--) {
    b[i] /= l[i * size + i];

    for (let k = 0; k < i; k++) b[k] -= l[i * size + k] * b[i];
  }
}

/** The eigenvalues of a symmetric matrix, and the eigenvectors in the rows of `vectors` (Jacobi rotations). */
export function eigen(matrix: Float64Array, size: number) {
  const a = matrix.slice();
  const vectors = new Float64Array(size * size);

  for (let i = 0; i < size; i++) vectors[i * size + i] = 1;

  /** Turn rows `p` and `q` of `m` into each other. */
  const turn = (m: Float64Array, p: number, q: number, c: number, s: number) => {
    for (let k = 0; k < size; k++) {
      const [u, v] = [m[p * size + k], m[q * size + k]];
      m[p * size + k] = c * u - s * v;
      m[q * size + k] = s * u + c * v;
    }
  };

  for (let sweep = 0; sweep < 30; sweep++) {
    let turned = false;

    for (let p = 0; p < size; p++) {
      for (let q = p + 1; q < size; q++) {
        const off = a[p * size + q];
        const [app, aqq] = [a[p * size + p], a[q * size + q]];

        if (Math.abs(off) <= 1e-17 * Math.sqrt(Math.abs(app * aqq)) || off === 0) continue;
        turned = true;
        const theta = (aqq - app) / (2 * off);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.hypot(theta, 1));
        const c = 1 / Math.hypot(t, 1);
        turn(a, p, q, c, t * c);

        for (let k = 0; k < size; k++) {
          const [u, v] = [a[k * size + p], a[k * size + q]];
          a[k * size + p] = c * u - t * c * v;
          a[k * size + q] = t * c * u + c * v;
        }

        turn(vectors, p, q, c, t * c);
      }
    }

    if (!turned) break;
  }

  return { values: Float64Array.from({ length: size }, (_, i) => a[i * size + i]), vectors };
}
