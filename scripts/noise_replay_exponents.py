"""Replay continuous heading increments and score the same windows as slide 8."""

import argparse
from pathlib import Path

import numpy as np
from noise_behavior import load, wrap
from noise_bias_variance import motion_windows
from noise_dynamic import block_predictions
from noise_mechanisms import SEED, save
from noise_return import Windows
from noise_return_memory import Noorman, Tuned, interval


def simulate(d, gains, model=None, *, paired=False, steps=40):
    if model is None:
        model = Tuned()
    speed = np.diff(d.p, axis=1) * 10
    scaled = speed * np.repeat(gains.T, 2400, axis=1)[:, :-1]
    commands = [] if paired else [scaled]
    for seed in range(SEED, SEED + 3):
        rng = np.random.default_rng(seed)
        additive = 16 * rng.normal(size=speed.shape)
        multiplicative = 0.5 * speed * rng.normal(size=speed.shape)
        commands.append(scaled + (additive + multiplicative))
        if paired:
            commands.append(scaled + multiplicative)
    drive = np.concatenate(commands)
    state = model.initial(np.zeros(len(drive)))
    duration = np.full(len(drive), 0.1)
    phase = np.empty((len(drive), d.p.shape[1]))
    phase[:, 0] = model.read(state)
    for t in range(drive.shape[1]):
        interval(model, state, drive[:, t], duration, steps)
        phase[:, t + 1] = model.read(state)
        if (t + 1) % 2400 == 0:
            print(t + 1, flush=True)
    return phase.reshape(len(commands), *d.p.shape)


def main(path, ring_size=None):
    d = Windows(*load(path), lag=0)
    pred, gains = block_predictions(d)
    model = Noorman(ring_size) if ring_size else Tuned()
    phase = simulate(d, gains, model)
    curves = {}
    for n, start, end, group, use in motion_windows(d):
        for fly in d.animals:
            record, loc = np.nonzero(use & (d.ids[:, None] == fly))
            left, right = start[loc], end[loc]
            expected = pred[record, right] - pred[record, left]
            change = phase[:, record, right] - phase[:, record, left]
            sd = wrap(change - expected).std(axis=1)
            curves.setdefault((fly, group), []).append((n / 10, sd))
    rows = []
    for (fly, group), points in curves.items():
        times, values = zip(*points, strict=True)
        slopes = np.polyfit(np.log(times), np.log(values), 1)[0]
        for index, slope in enumerate(slopes):
            rows.append(
                {
                    "fly": fly,
                    "group": group,
                    "seed": SEED + index - 1 if index else "clean",
                    "sd_alpha": slope,
                    "sd_1s": values[0][index],
                    "sd_8s": values[-1][index],
                }
            )
    suffix = f"_ring{ring_size}" if ring_size else ""
    save(f"return_replay_exponents{suffix}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--ring-size", type=int, choices=(6, 16))
    args = parser.parse_args()
    main(args.path, args.ring_size)
