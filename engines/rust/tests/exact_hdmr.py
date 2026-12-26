"""Refit one hard HDMR resample with 40 digits, and write ``exact_hdmr.json`` for ``test_hdmr.py``.

    uv run python tests/exact_hdmr.py dump case.npz
    uv run --no-project --with numpy --with mpmath --with gmpy2 python tests/exact_hdmr.py solve case.npz

The equations are those of ``src/hdmr.rs``: 4 inputs, 5 functions each, ridge 1e-6. Takes about 15 s.
"""

import json
import sys
from pathlib import Path

import numpy as np

CASE = {"n": 800, "m": 1, "d": 4, "r": 1, "low": 0.95, "seed": 0}
D, M1, M2, P, PAIRS = 4, 5, 25, 20, 6


def dump(path):
    from test_hdmr import _case

    basis, y, rows = _case(**CASE)
    np.savez(path, b=basis, y=y, r=rows[0])


def solve(path):
    import mpmath as mp

    mp.mp.dps = 40
    exact = np.frompyfunc(mp.mpf, 1, 1)
    root = mp.sqrt(mp.mpf(2) ** -52)
    ridge = mp.mpf(1e-6)

    def positive_solve(a, b):
        n, low, x = len(a), a.copy(), b.copy()
        for i in range(n):
            low[i, i] = mp.sqrt(low[i, i])
            low[i + 1 :, i] = low[i + 1 :, i] / low[i, i]
            for j in range(i + 1, n):
                low[j:, j] = low[j:, j] - low[j:, i] * low[j, i]
        for i in range(n):
            x[i] = (x[i] - low[i, :i].dot(x[:i])) / low[i, i]
        for i in reversed(range(n)):
            x[i] = (x[i] - low[i + 1 :, i].dot(x[i + 1 :])) / low[i, i]
        return x

    data = np.load(path)
    n = len(data["y"])
    count = np.bincount(data["r"], minlength=n)
    drawn = count > 0
    w = exact(count[drawn].astype(float))
    order = [f * D + j for j in range(D) for f in range(M1)] + list(range(P, data["b"].shape[1]))
    b, y = exact(data["b"][drawn][:, order]), exact(data["y"][drawn, 0])
    wb = b * w[:, None]
    h, sums = wb.T.dot(b), wb.sum(0)
    y = y - w.dot(y) / n
    z, total = wb.T.dot(y), w.dot(y * y)
    g1, g12, g22 = h[:P, :P], h[:P, P:], h[P:, P:]

    own = [slice(j * M1, (j + 1) * M1) for j in range(D)]
    ridged = [g1[s, s] + np.diag([ridge * np.trace(g1[s, s]) / M1] * M1) for s in own]
    c = np.concatenate([positive_solve(a, z[s]) for a, s in zip(ridged, own)])
    energy = [(c[s] ** 2).sum() for s in own]
    for _ in range(100):
        for a, s in zip(ridged, own):
            c[s] = positive_solve(a, z[s] - g1[s].dot(c) + g1[s, s].dot(c[s]))
        before, energy = energy, [(c[s] ** 2).sum() for s in own]
        if max(abs(p - q) for p, q in zip(before, energy)) <= mp.mpf(1e-3) * max(energy):
            break

    values, vectors = mp.eigsy(mp.matrix(g1.tolist()))
    values, vectors = np.array(list(values)), np.array(vectors.tolist())
    keep = values > root * max(values)
    a = (vectors[:, keep] / values[keep]).dot(vectors[:, keep].T).dot(g12)
    gt = g22 - g12.T.dot(a)
    pair = [slice(j * M2, (j + 1) * M2) for j in range(PAIRS)]
    ridged = gt.copy()
    for s in pair:
        lam = max(ridge * np.trace(gt[s, s]), root * np.trace(g22[s, s])) / M2
        for i in range(s.start, s.stop):
            ridged[i, i] += lam
    x = positive_solve(ridged, z[P:] - g12.T.dot(c) - a.T.dot(z[:P] - g1.dot(c)))

    g = np.concatenate([c - a.dot(x), x])
    ht = h.dot(g) - sums * (sums.dot(g) / n)
    ht_pair, sums_pair = ht[P:] - a.T.dot(ht[:P]), sums[P:] - a.T.dot(sums[:P])
    sa = [c[s].dot(g1[s, s]).dot(c[s]) - sums[s].dot(c[s]) ** 2 / n for s in own]
    sa += [x[s].dot(gt[s, s]).dot(x[s]) - sums_pair[s].dot(x[s]) ** 2 / n for s in pair]
    both = [c[s].dot(ht[s]) for s in own] + [x[s].dot(ht_pair[s]) for s in pair]
    out = {
        "case": CASE,
        "Sa": [float(v / total) for v in sa],
        "S": [float(v / total) for v in both],
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"dump": dump, "solve": solve}[sys.argv[1]](sys.argv[2])
