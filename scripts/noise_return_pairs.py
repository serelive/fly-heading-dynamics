"""Separate travel and duration by pairing similar, disjoint events in the same trial."""

import sys
from collections import defaultdict

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save
from noise_return import Windows, mae, mean
from noise_return_time import DURATIONS
from scipy.spatial import cKDTree


def candidates(d, trial, n):
    t = np.arange(30, d.p.shape[1] - n - 10)
    net = d.p[trial, t + n] - d.p[trial, t]
    q = np.minimum(d.r[trial, t + 2], d.r[trial, t + n + 2])
    use = (abs(net) < 10) & (q > 0.125)
    t = t[use]
    index = t[:, None] + np.arange(n + 1)
    speed = abs(d.v[trial, index])
    err = wrap(d.b[trial, t + n + 2] - d.b[trial, t + 2] - d.g[trial] * net[use])
    return {
        "start": t,
        "end": t + n,
        "net": net[use],
        "error": err,
        "travel": np.trapezoid(speed, dx=0.1, axis=1),
        "quality": q[use],
        "average": d.r[trial, index + 2].mean(1),
        "walk": abs(d.f[trial, index]).mean(1),
        "edges": speed[:, [0, -1]].mean(1),
    }


def match(a, b, first, second, scales, n_frames):
    # Sort all candidates by the largest normalized difference. The response is never a feature.
    left = np.flatnonzero(first)
    right = np.flatnonzero(second)
    if not len(left) or not len(right):
        return

    def tree(values, indices):
        design = np.column_stack([values[key][indices] / scale for key, scale in scales.items()])
        return cKDTree(design)

    pairs = tree(a, left).sparse_distance_matrix(
        tree(b, right), 1, p=np.inf, output_type="coo_matrix"
    )
    occupied = np.zeros(n_frames, bool)
    for index in np.argsort(pairs.data):
        i, j = left[pairs.row[index]], right[pairs.col[index]]
        start, stop = a["start"][i], a["end"][i]
        other, last = b["start"][j], b["end"][j]
        if stop + 10 >= other and last + 10 >= start:
            continue
        if occupied[start : stop + 1].any() or occupied[other : last + 1].any():
            continue
        occupied[start : stop + 1] = True
        occupied[other : last + 1] = True
        yield i, j


def matched_trials(d):
    results = defaultdict(list)
    for trial in np.flatnonzero(d.good.any(1)):
        windows = {n: candidates(d, trial, n) for n in DURATIONS}
        for n in DURATIONS[:-1]:
            for test in ("duration", "duration_nearby", "travel", "quiet"):
                m = n * 2 if test.startswith("duration") else n
                a, b = windows[n], windows[m]
                scales = {"net": 5, "quality": 0.07, "average": 0.1, "walk": 0.5, "edges": 45}
                if m != n:
                    # Both windows satisfy the return definition. Hold absolute travel nearly fixed.
                    first, second = a["travel"] > 3 * m, b["travel"] > 3 * m
                    scales["travel"] = 12
                    if test == "duration_nearby":
                        scales["start"] = 1200
                else:
                    # Same duration. Compare average speeds of 30--40 vs 60--100 degrees/s.
                    first = (a["travel"] > 3 * n) & (a["travel"] < 4 * n)
                    second = (b["travel"] > 6 * n) & (b["travel"] < 10 * n)
                    if test == "quiet":
                        first = (a["travel"] > 0) & (a["travel"] < 0.5 * n)
                        second = (b["travel"] > 3 * n) & (b["travel"] < 7 * n)
                key = (d.ids[trial], test, n, m)
                for i, j in match(a, b, first, second, scales, d.p.shape[1]):
                    results[key].append(
                        (
                            a["error"][i],
                            b["error"][j],
                            a["travel"][i],
                            b["travel"][j],
                            a["quality"][i],
                            b["quality"][j],
                            a["walk"][i],
                            b["walk"][j],
                        )
                    )
    rows = []
    for (fly, test, n, m), values in sorted(results.items()):
        first, second, path1, path2, q1, q2, walk1, walk2 = np.asarray(values).T
        rows.append(
            {
                "fly": fly,
                "test": test,
                "short": n / 10,
                "long": m / 10,
                "pairs": len(values),
                "mae1": mae(first),
                "mae2": mae(second),
                "change": mae(second) - mae(first),
                "path1": mean(path1),
                "path2": mean(path2),
                "path_diff": mae(path1 - path2),
                "quality1": mean(q1),
                "quality2": mean(q2),
                "walk1": mean(walk1),
                "walk2": mean(walk2),
            }
        )
    save("return_pairs.csv", rows)


if __name__ == "__main__":
    matched_trials(Windows(*load(sys.argv[1])))
