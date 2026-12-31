"""Replay continuous heading increments and score the same windows as slide 8."""

import sys
from pathlib import Path

import numpy as np
from noise_behavior import load, wrap
from noise_bias_variance import motion_windows
from noise_dynamic import block_predictions
from noise_mechanisms import SEED, save
from noise_return import Windows
from noise_return_memory import Tuned, interval


def simulate(d, gains):
    speed = np.diff(d.p, axis=1) * 10
    scaled = speed * np.repeat(gains.T, 2400, axis=1)[:, :-1]
    commands = [scaled]
    for seed in range(SEED, SEED + 3):
        rng = np.random.default_rng(seed)
        noise = 16 * rng.normal(size=speed.shape) + 0.5 * speed * rng.normal(size=speed.shape)
        commands.append(scaled + noise)
    drive = np.concatenate(commands)
    model = Tuned()
    state = model.initial(np.zeros(len(drive)))
    duration = np.full(len(drive), 0.1)
    phase = np.empty((len(drive), d.p.shape[1]))
    phase[:, 0] = model.read(state)
    for t in range(drive.shape[1]):
        interval(model, state, drive[:, t], duration, 40)
        phase[:, t + 1] = model.read(state)
        if (t + 1) % 2400 == 0:
            print(t + 1, flush=True)
    return phase.reshape(len(commands), *d.p.shape)


def main(path):
    d = Windows(*load(path), lag=0)
    pred, gains = block_predictions(d)
    phase = simulate(d, gains)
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
    save("return_replay_exponents.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
