"""Fit speed persistence upstream of P-EN and separate it from calcium filtering.
Run from the project root after noise_return_closure.py. Times in seconds.
"""

import sys

import numpy as np
from noise_behavior import load, wrap
from noise_delay import observed, stops
from noise_mechanisms import save
from noise_return import Windows
from noise_return_memory import Returns, Tuned

SPEED = (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)
CALCIUM = (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6)
PAIRS = ((0, 2), (0, 5), (0, 10), (2, 10), (5, 10))


def simulate(position, tau, steps=20):
    # Each frame has a constant ball command. Solve the speed filter exactly
    # at both RK2 evaluation times, holding the final ball angle after a stop.
    model = Tuned()
    state = model.initial(np.zeros(len(position)))
    z = np.empty(position.shape, complex)
    h = 0.1 / steps
    decay = np.exp(-0.5 * h / tau) if tau else 0.0
    velocity = np.zeros((len(position), 1))
    for k in range(position.shape[1]):
        z[:, k] = (state[:, :54] @ model.vector).conj()
        if k + 1 == position.shape[1]:
            break
        command = -np.deg2rad(position[:, k + 1] - position[:, k])[:, None] * 10
        if not tau:
            velocity = command
        for _ in range(steps):
            half = command + (velocity - command) * decay
            mid = state + model.derivative(state, velocity) * (0.5 * h)
            state += h * model.derivative(mid, half)
            velocity = command + (half - command) * decay
    return z


def replay(position, tau, steps=20):
    return np.vstack(
        [
            simulate(batch, tau, steps)
            for batch in np.array_split(position, max(1, int(np.ceil(len(position) / 128))))
        ]
    )


def gain_for_trials(d):
    return np.array(
        [
            np.median(d.g[(d.ids == fly) & (np.arange(len(d.ids)) != i)])
            for i, fly in enumerate(d.ids)
        ]
    )


def experiment(d, threshold):
    i, t = stops(d, threshold)
    fly = d.ids[i]
    gain = gain_for_trials(d)[i]
    clock = t[:, None] + np.minimum(np.arange(-30, 17), 0)
    position = d.p[i[:, None], clock]
    pos = (position - position[:, :1]) * gain[:, None]
    real = np.stack([wrap(d.b[i, t + b] - d.b[i, t + a]) for a, b in PAIRS])
    forecasts = {}
    for tau in SPEED:
        z = replay(pos, tau)
        if tau in (0, 0.2):
            check = replay(pos[:32], tau, 40)
            print(
                "max step difference",
                tau,
                abs(np.angle(z[:32] / check, deg=True)).max(),
                flush=True,
            )
        for ca in CALCIUM:
            phase = observed(z, ca)
            for lag in range(6) if tau == 0 else [0]:
                forecasts[tau, ca, lag] = np.stack(
                    [wrap(phase[:, 30 + b - lag] - phase[:, 30 + a - lag]) for a, b in PAIRS]
                )
    masks = np.stack([(d.r[i, t + a] > 0.125) & (d.r[i, t + b] > 0.125) for a, b in PAIRS])
    families = {
        "calcium": lambda v, c, l: v == l == 0,
        "delay": lambda v, c, l: v == 0,
        "decay": lambda v, c, l: l == 0,
        "speed_only": lambda v, c, l: c == l == 0,
        "bare": lambda v, c, l: v == c == l == 0,
        "fixed_ca": lambda v, c, l: c == 0.15 and l == 0,
        "zero": lambda v, c, l: False,
    }
    error = {key: np.abs(wrap(real - y)) for key, y in forecasts.items()}
    loss = {
        key: np.array(
            [
                np.mean([np.mean(e[k, (fly == animal) & masks[k]]) for k in (0, 1, 2)])
                for animal in d.animals
            ]
        )
        for key, e in error.items()
    }
    grid = [
        {"speed_tau": v, "ca_tau": c, "delay": l / 10, "mean_mae": loss[v, c, l].mean()}
        for v, c, l in forecasts
    ]
    save(f"return_observation_decay_{threshold}_grid.csv", grid)
    results = []
    examples = []
    for animal in d.animals:
        for name, valid in families.items():
            if name == "zero":
                v = c = l = 0
                pred = np.zeros_like(real)
            else:
                v, c, l = min(
                    (key for key in forecasts if valid(*key)),
                    key=lambda key: loss[key][d.animals != animal].mean(),
                )
                pred = forecasts[v, c, l]
            for k, (a, b) in enumerate(PAIRS):
                use = (fly == animal) & masks[k]
                y = real[k, use]
                x = pred[k, use]
                e = wrap(y - x)
                results.append(
                    {
                        "fly": animal,
                        "model": name,
                        "first": a,
                        "last": b,
                        "n": len(e),
                        "speed_tau": v,
                        "ca_tau": c,
                        "delay": l / 10,
                        "mae": abs(e).mean(),
                        "rmse": np.sqrt(np.mean(e**2)),
                        "direction": np.mean(x * y > 0),
                        "actual_abs": abs(y).mean(),
                        "pred_abs": abs(x).mean(),
                    }
                )
                for j in np.flatnonzero(use):
                    examples.append(
                        {
                            "fly": animal,
                            "record": i[j] + 1,
                            "frame": t[j],
                            "model": name,
                            "first": a,
                            "last": b,
                            "actual": real[k, j],
                            "prediction": pred[k, j],
                            "prior_turn": d.p[i[j], t[j]] - d.p[i[j], t[j] - 5],
                        }
                    )
    save(f"return_observation_decay_{threshold}_scores.csv", results)
    save(f"return_observation_decay_{threshold}_events.csv", examples)
    print("completed", threshold, flush=True)


def returns(d):
    # Transfer the two stop-calibrated time constants to the original 3015 events.
    ev = Returns.read(d)
    gain = ev.heldout_gain(d)
    elapsed = ev.end - ev.start
    fly = d.ids[ev.record]
    grid = [(0, 0.2), (0.15, 0), (0.05, 0.15), (0.15, 0.2)]
    preds = {pair: np.empty(len(elapsed)) for pair in grid}
    order = np.argsort(elapsed)
    for start in range(0, len(order), 128):
        ix = order[start : start + 128]
        frames = np.arange(-30, int(np.ceil(max(elapsed[ix]))) + 10)
        p = d.p[ev.record[ix, None], ev.start[ix, None] + frames]
        position = (p - p[:, :1]) * gain[ix, None]
        for tau in sorted({v for v, c in grid}):
            z = simulate(position, tau)
            for v, c in grid:
                if v != tau:
                    continue
                phase = observed(z, c)
                last = 32 + elapsed[ix]
                left = last.astype(int)
                row = np.arange(len(ix))
                end = phase[row, left] + (last - left) * (phase[row, left + 1] - phase[row, left])
                preds[v, c][ix] = wrap(end - phase[:, 32])
    results = []
    for animal in d.animals:
        m = fly == animal
        for (v, c), pred in preds.items():
            results.append(
                {
                    "fly": animal,
                    "n": m.sum(),
                    "speed_tau": v,
                    "ca_tau": c,
                    "before": abs(ev.error[m]).mean(),
                    "after": abs(wrap(ev.error[m] - pred[m])).mean(),
                }
            )
    save("return_observation_decay_transfer.csv", results)


if __name__ == "__main__":
    data = Windows(*load(sys.argv[1]))
    for threshold in (5, 10):
        experiment(data, threshold)

    returns(data)
