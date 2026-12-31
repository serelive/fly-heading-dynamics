"""Decompose slide 8 residuals. Run with the path to Noorman2024.mat."""

import sys
from pathlib import Path

import numpy as np
from noise_behavior import load, wrap
from noise_dynamic import block_predictions
from noise_mechanisms import save
from noise_return import Windows
from noise_return_external import separated


def summarize(trials):
    errors = np.concatenate(trials)
    mean = errors.mean()
    mse = np.mean(errors**2)
    variance = errors.var()
    assert np.isclose(mse, mean**2 + variance)
    total = errors.sum()
    within = 0.0
    heldout = 0.0
    signs = []
    for trial in trials:
        if not trial.size:
            continue
        signs.append(trial.mean() > 0)
        within += np.sum((trial - trial.mean()) ** 2)
        other_mean = (total - trial.sum()) / (errors.size - trial.size)
        heldout += np.sum(wrap(trial - other_mean) ** 2)
    return {
        "n": errors.size,
        "mae": np.mean(abs(errors)),
        "mean": mean,
        "mse": mse,
        "bias_fraction": mean**2 / mse,
        "sd": np.sqrt(variance),
        "centered_mae": np.mean(abs(errors - mean)),
        "within_trial_sd": np.sqrt(within / errors.size),
        "circular_sd": np.rad2deg(
            np.sqrt(-2 * np.log(abs(np.exp(1j * np.deg2rad(errors)).mean())))
        ),
        "trials": len(signs),
        "positive_trials": sum(signs),
        "heldout_mse_reduction": 1 - heldout / (errors.size * mse),
    }


def motion_windows(d):
    acc = np.cumsum(abs(d.v), axis=1)
    for n in range(10, 81, 5):
        start = np.arange(30, d.p.shape[1] - n - 6)
        start = start[start // 2400 == (start + n + 5) // 2400]
        end = start + n
        net = d.p[:, end] - d.p[:, start]
        travel = (acc[:, end] - acc[:, start] + 0.5 * (abs(d.v[:, start]) - abs(d.v[:, end]))) * 0.1
        valid = (d.r[:, start] > 0.125) & (d.r[:, end] > 0.125) & (abs(net) < 10)
        for group, motion in [("back", travel > 3 * n), ("slow", travel < 0.5 * n)]:
            yield n, start, end, group, valid & motion


def main(path):
    d = Windows(*load(path), lag=0)
    pred, _ = block_predictions(d)
    rows = []
    for n, start, end, group, use in motion_windows(d):
        err = wrap(d.b[:, end] - d.b[:, start] - (pred[:, end] - pred[:, start]))
        for fly in d.animals:
            ids = np.flatnonzero(d.ids == fly)
            for sample in ("all", "disjoint"):
                trials = []
                for j in ids:
                    mask = use[j] if sample == "all" else separated(start, use[j], n)
                    trials.append(err[j, mask])
                row = {"fly": fly, "group": group, "seconds": n / 10, "sample": sample}
                rows.append({**row, **summarize(trials)})
    save("return_observation_bias_variance.csv", rows)
    series = {}
    for row in rows:
        key = row["fly"], row["group"], row["sample"]
        series.setdefault(key, []).append(row)
    exponents = []
    for (fly, group, sample), points in series.items():
        result = {"fly": fly, "group": group, "sample": sample}
        log_time = np.log([point["seconds"] for point in points])
        for metric in ("mae", "centered_mae", "sd", "within_trial_sd", "circular_sd"):
            values = [point[metric] for point in points]
            result[metric + "_alpha"] = np.polyfit(log_time, np.log(values), 1)[0]
        exponents.append(result)
    save("return_observation_bias_exponents.csv", exponents)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
