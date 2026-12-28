/**
 * Sorts the rows of a table by each input, once. The returned function gives the order of any drawn rows:
 * ascending in input `d`, equal values as drawn, like the stable sorts in Python. It uses its array again.
 */
export function rowSorter(x: Float64Array, D: number, n: number): (rows: Int32Array, d: number) => Int32Array {
  // The place of every row in the order of each input. Equal values share a place.
  const places = Array.from({ length: D }, (_, d) => {
    const order = Int32Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a * D + d] - x[b * D + d]);
    const place = new Int32Array(n);

    for (let i = 1; i < n; i++) place[order[i]] = place[order[i - 1]] + (x[order[i] * D + d] === x[order[i - 1] * D + d] ? 0 : 1);

    return place;
  });

  const next = new Int32Array(n + 1);
  const drawn = new Int32Array(n);

  return (rows, d) => {
    // A counting sort by place. It keeps the drawn order of equal values.
    const place = places[d];
    next.fill(0);

    for (const row of rows) next[place[row] + 1]++;

    for (let p = 0; p < n; p++) next[p + 1] += next[p];

    for (const row of rows) drawn[next[place[row]]++] = row;

    return drawn.subarray(0, rows.length);
  };
}
