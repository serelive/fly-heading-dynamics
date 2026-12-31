"""Matched noise ablations with leave-one-fly-out readout calibration."""

import argparse
from pathlib import Path

import numpy as np
from noise_behavior import load, wrap
from noise_bias_variance import motion_windows
from noise_dynamic import block_predictions
from noise_mechanisms import SEED, save
from noise_paths import input_path
from noise_replay_exponents import simulate
from noise_return import Windows
from noise_return_external import separated


def indices(d, start, use, fly, n, disjoint):
    mask = use & (d.ids[:, None] == fly)
    if disjoint:
        for j in np.flatnonzero(d.ids == fly):
            loc = separated(start, mask[j], n)
            mask[j] = False
            mask[j, loc] = True
    return np.nonzero(mask)


def residuals(d, phase, pred, rec, left, right):
    expected = pred[rec, right] - pred[rec, left]
    truth = wrap(d.b[rec, right] - d.b[rec, left] - expected)
    replay = wrap(phase[:, :, rec, right] - phase[:, :, rec, left] - expected)
    return truth, replay


def fit_readout(d, phase, pred):
    # At one second, two independent endpoint errors contribute 2 * sigma**2.
    n, start, end, _, use = next(w for w in motion_windows(d) if w[3] == "slow")
    assert n == 10
    excess = []
    for fly in d.animals:
        rec, loc = indices(d, start, use, fly, n, False)
        truth, replay = residuals(d, phase, pred, rec, start[loc], end[loc])
        excess.append(truth.var() - np.median(replay.var(axis=-1), axis=0))
    sigma = {}
    for fly in d.animals:
        train = np.asarray(excess)[d.animals != fly]
        sigma[fly] = np.sqrt(np.maximum(np.median(train, axis=0), 0) / 2)
    return sigma


def main(path, cache=None):
    d = Windows(*load(path), lag=0)
    pred, gains = block_predictions(d)
    if cache:
        with np.load(input_path(cache)) as data:
            phase = data["phase"]
    else:
        phase = simulate(d, gains, paired=True, steps=8)
    phase = phase.reshape(3, 2, *d.p.shape)
    sigma = fit_readout(d, phase, pred)
    # Use the same readout noise for C and D, including shared window endpoints.
    readout = np.random.default_rng(SEED + 100).normal(size=(3, *d.p.shape))
    curves = {}
    for n, start, end, group, use in motion_windows(d):
        for fly in d.animals:
            for sample in ("all", "disjoint"):
                rec, loc = indices(d, start, use, fly, n, sample == "disjoint")
                left, right = start[loc], end[loc]
                truth, replay = residuals(d, phase, pred, rec, left, right)
                diff = readout[:, rec, right] - readout[:, rec, left]
                a, b = replay[:, 0], replay[:, 1]
                c = wrap(b + sigma[fly][1] * diff)
                full = wrap(a + sigma[fly][0] * diff)
                for label, err in zip("ABCD", (a, b, c, full), strict=True):
                    key = fly, group, sample, label
                    curves.setdefault(key, []).append((n / 10, truth.std(), err.std(axis=1)))
    rows = []
    for (fly, group, sample, label), points in curves.items():
        time, obs, sds = zip(*points, strict=True)
        obs = np.asarray(obs)
        sds = np.asarray(sds)
        observed_alpha = np.polyfit(np.log(time), np.log(obs), 1)[0]
        alpha = np.polyfit(np.log(time), np.log(sds), 1)[0]
        estimate = np.median(sds, axis=1)
        rows.append(
            {
                "fly": fly,
                "group": group,
                "sample": sample,
                "model": label,
                "sigma_deg": {"A": 0, "B": 0, "C": sigma[fly][1], "D": sigma[fly][0]}[label],
                "real_1s": obs[0],
                "real_8s": obs[-1],
                "real_alpha": observed_alpha,
                "sd_1s": estimate[0],
                "sd_8s": estimate[-1],
                "alpha": np.median(alpha),
                "curve_mae": np.mean(abs(estimate - obs)),
                "mae_after_1s": np.mean(abs(estimate[1:] - obs[1:])),
                "alpha_error": abs(np.median(alpha) - observed_alpha),
                **{f"alpha_seed{i}": value for i, value in enumerate(alpha)},
            }
        )
    save("return_replay_noise_ablation.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--cache", help="Optional paired phase archive from this dataset")
    args = parser.parse_args()
    main(args.path, args.cache)
