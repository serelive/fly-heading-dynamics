"""Compare pooled and trial gains on identical 2 s windows and later test periods."""

import sys

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save


def fit(x, y, mask):
    a = x[mask]
    return a @ y[mask] / (a @ a)


def main(path):
    ids, v, _, p, b, r = load(path)
    t = np.arange(30, p.shape[1] - 26, 20)
    x = p[:, t + 20] - p[:, t]
    y = b[:, t + 22] - b[:, t + 2]
    travel = np.trapezoid(abs(v[:, t[:, None] + np.arange(21)]), dx=0.1, axis=2)
    good = (r[:, t + 2] > 0.125) & (r[:, t + 22] > 0.125)
    rows, gains = [], []
    for fly in np.setdiff1d(ids, [377, 378]):
        mask = good & (ids[:, None] == fly)
        trial, j = np.where(mask)
        a, s = x[mask], y[mask]
        path_length = travel[mask]
        tests = {
            "turn": (abs(a) > 30) & (path_length > 60),
            "back": (abs(a) < 10) & (path_length > 60),
        }
        time = t[j]
        for split in ("full", "future", "blocks"):
            errors = {
                name: np.full(len(a), np.nan) for name in ["unit", "pooled", "separate", "other"]
            }
            blocks = time // 2400 if split == "blocks" else np.zeros_like(time)
            for block in np.unique(blocks):
                train = np.ones(len(a), dtype=bool)
                test = blocks == block
                if split == "future":
                    train = time + 22 < 6000
                    test = time >= 6000
                if split == "blocks":
                    train = (time + 22 < block * 2400) | (time >= (block + 1) * 2400)
                    test &= time + 22 < (block + 1) * 2400
                pooled = fit(a, s, train)
                for i in np.unique(trial):
                    use = test & (trial == i)
                    own = fit(a, s, train & (trial == i))
                    other = fit(a, s, trial != i)
                    gains.append(
                        {
                            "fly": fly,
                            "split": split,
                            "trial": i,
                            "block": block,
                            "separate": own,
                            "pooled": pooled,
                            "other": other,
                        }
                    )
                    for label, g in [
                        ("unit", 1),
                        ("pooled", pooled),
                        ("separate", own),
                        ("other", other),
                    ]:
                        errors[label][use] = abs(wrap(s[use] - g * a[use]))
            for group, condition in tests.items():
                keep = condition & np.isfinite(errors["unit"])
                row = {"fly": fly, "split": split, "group": group, "n": keep.sum()}
                for label, err in errors.items():
                    row[label] = err[keep].mean()
                rows.append(row)
    save("trial_gain_errors.csv", rows)
    save("trial_gain_fit.csv", gains)


if __name__ == "__main__":
    main(sys.argv[1])
