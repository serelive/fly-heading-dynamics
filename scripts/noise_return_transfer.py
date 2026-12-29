"""Out-of-sample error growth and continuous, noise-free replay.

Calibrate a trial's gain and error scale exclusively on other movements in
other four-minute blocks. Score return windows in the withheld block. An
independent comparison reuses noise_fair_replay.py's deterministic trajectories.
"""

import sys

import numpy as np
from connection_tuning import rebalance
from noise_behavior import load, wrap
from noise_mechanisms import network_run, save
from noise_paths import input_path
from noise_return import Windows, gain, mae, mean
from noise_return_time import DURATIONS

from fly_heading_dynamics import Network, initial_bump
from fly_heading_dynamics.simulation import population_vector, shift_state

BLOCK = 2400


def trial_windows(d, trial, n):
    # Discard both margins for the preceding strength, the lag and smoothing.
    t = np.arange(30, d.p.shape[1] - n - 10)
    t = t[(t % BLOCK >= 25) & (t % BLOCK + n + 10 < BLOCK)]
    x = d.p[trial, t + n] - d.p[trial, t]
    q = np.minimum(d.r[trial, t + 2], d.r[trial, t + n + 2])
    speed = d.v[trial, t[:, None] + np.arange(n + 1)]
    travel = np.trapezoid(abs(speed), dx=0.1, axis=1)
    good = (q > 0.125) & (travel > 3 * n)
    # The 1-s calibration set excludes near-returns. Only near-returns are tested.
    good &= (abs(x) >= 10) if n == 10 else (abs(x) < 10)
    t = t[good]
    seconds = np.full(len(t), n / 10)
    prior = d.r[trial, t[:, None] + np.arange(-18, -8)].mean(1)
    return {
        "block": t // BLOCK,
        "net": x[good],
        "travel": travel[good],
        "observed": d.b[trial, t + n + 2] - d.b[trial, t + 2],
        "flat": np.ones(len(t)),
        "sqrt": np.sqrt(seconds),
        "linear": seconds,
        "sqrt_travel": np.sqrt(travel[good]),
        "sqrt_energy": np.sqrt(np.trapezoid(speed[good] ** 2, dx=0.1, axis=1)),
        "prior": np.sqrt(seconds / np.maximum(0.1, prior)),
        "endpoint": np.sqrt(seconds / q[good]),
    }


def circular_predictions(steps, seconds):
    """Three empirical predictions for |summed error|, including circular wrap.

    Average over independent draws exactly by convolution on a 0.25-degree grid.
    Using a single draw, repeated or unchanged, supplies two alternative distributions.
    """
    resolution = 0.25
    bins = round(360 / resolution)
    grid = np.arange(bins)
    hist = np.bincount(np.rint(steps / resolution).astype(int) % bins, minlength=bins) / len(steps)
    summed = np.fft.irfft(np.fft.rfft(hist) ** seconds, n=bins)
    coherent = np.bincount(grid * seconds % bins, weights=hist, minlength=bins)
    return {"one": hist, "independent": summed, "fixed_rate": coherent}


def circular_score(predictions, err):
    """CRPS on absolute deviations (0 to 180°), integrated at the same grid points."""
    rows = []
    for name, pdf in predictions.items():
        size = len(pdf)
        grid = np.minimum(np.arange(size), size - np.arange(size))
        step = 360 / size
        actual = np.rint(abs(err) / step).astype(int)
        observed = np.bincount(actual, minlength=1 + size // 2).cumsum() / len(err)
        predicted = np.bincount(grid, weights=pdf).cumsum()
        # E[(predicted CDF - I{observed error <= angle})^2] integrated over angle.
        score = step * np.sum(predicted**2 - 2 * observed * predicted + observed)
        rows.append(
            {
                "method": name,
                "estimate": step * (grid @ pdf),
                "over30": np.sum(pdf[grid * step > 30]),
                "crps": score,
            }
        )
    return rows


def validate(d, source, rows, distributions):
    methods = ("flat", "sqrt", "linear", "sqrt_travel", "sqrt_energy", "prior", "endpoint")
    for trial in np.flatnonzero(d.good.any(1)):
        curves = [trial_windows(d, trial, n) for n in DURATIONS]
        one = curves[0]
        for group in ("other", "directed"):
            eligible = np.ones_like(one["net"], bool)
            if group == "directed":
                eligible &= abs(one["net"]) > 0.75 * one["travel"]
            for block in range(5):
                fit = (one["block"] != block) & eligible
                if fit.sum() < 25:
                    continue
                g = gain(one["net"], one["observed"], fit)
                steps = wrap(one["observed"][fit] - g * one["net"][fit])
                scale = {name: mae(steps) / mean(one[name][fit]) for name in methods}
                for n, sample in zip(DURATIONS[1:], curves[1:], strict=True):
                    use = sample["block"] == block
                    if not use.any():
                        continue
                    errors = abs(wrap(sample["observed"][use] - g * sample["net"][use]))
                    info = {
                        "source": source,
                        "train": group,
                        "fly": d.ids[trial],
                        "record": trial + 1,
                        "block": block,
                        "seconds": n // 10,
                        "fit_n": fit.sum(),
                        "n": len(errors),
                        "gain": g,
                        "observed": mean(errors),
                        "observed_over30": mean(errors > 30),
                    }
                    for name in methods:
                        estimate = scale[name] * sample[name][use]
                        rows.append(
                            {
                                **info,
                                "method": name,
                                "estimate": mean(estimate),
                                "mse": mean((estimate - errors) ** 2),
                            }
                        )
                    predictions = circular_predictions(steps, n // 10)
                    for row in circular_score(predictions, errors):
                        distributions.append({**info, **row})


def replay(d, source, cache):
    # Models were driven by piecewise-linear interpolation of the sampled angular velocity.
    # Use the integrated input as the primary reference for this comparison.
    np.testing.assert_array_equal(cache["ids"], d.ids)
    np.testing.assert_array_equal(cache["speed"], d.v)
    signals = {"EPG": (d.b, 2)}
    for model in ("original", "tuned", "ring6", "ring16"):
        signals[model] = (-np.rad2deg(np.unwrap(cache[model], axis=1)), 0)
    calibration = {}
    for name, (angle, lag) in signals.items():
        delta = angle[:, d.t + 20 + lag] - angle[:, d.t + lag]
        calibration[name] = gain(d.x, delta, d.good)
    rows = []
    acc = np.cumsum(abs(d.v), axis=1)
    for n in DURATIONS:
        t = np.arange(30, d.p.shape[1] - n - 6)
        x = d.p[:, t + n] - d.p[:, t]
        q = np.minimum(d.r[:, t + 2], d.r[:, t + n + 2])
        length = (acc[:, t + n] - acc[:, t] + 0.5 * (abs(d.v[:, t]) - abs(d.v[:, t + n]))) * 0.1
        mask = (abs(x) < 10) & (q > 0.125) & (length > 3 * n) & d.good.any(1)[:, None]
        i, j = np.where(mask)
        k = t[j]
        errors = {
            name: wrap(z[i, k + n + lag] - z[i, k + lag] - calibration[name][i] * x[i, j])
            for name, (z, lag) in signals.items()
        }
        for animal in d.animals:
            which = d.ids[i] == animal
            observed = errors["EPG"][which]
            for name, err in errors.items():
                simulated = err[which]
                rows.append(
                    {
                        "source": source,
                        "fly": animal,
                        "seconds": n // 10,
                        "name": name,
                        "n": len(simulated),
                        "mae": mae(simulated),
                        "gain": mean(calibration[name][d.ids == animal]),
                        "same": mean(observed * simulated > 0),
                        "corr": np.corrcoef(observed, simulated)[0, 1],
                    }
                )
    return rows


def aligned_replay(d):
    """Test sensitivity to the input phase of the two 72-unit models on 2-s returns.

    Give the model the measured initial direction, rounding to 1 degree, and a
    shifted copy of its stationary profile. The orientation of the model lattice
    is unknown: select one offset per animal using its other trials. No simulated
    process noise or indicator response is added.
    """
    i, j = np.where(d.back)
    frames = d.t[j]
    calibration = gain(d.x, d.y, d.good & (abs(d.x) >= 10))
    x = d.x[i, j]
    observed = wrap(d.y[i, j] - calibration[i] * x)
    rows = []
    for model, network in [("original", Network(1.0)), ("tuned", rebalance())]:
        base = initial_bump(network, tight=True)
        zero = np.angle(population_vector(base[None, :], network)[0][0], deg=True)
        grid = np.arange(360)
        profiles = np.stack([shift_state(network, base, angle - zero) for angle in grid])
        actual = np.angle(population_vector(profiles, network)[0], deg=True)
        np.testing.assert_allclose(wrap(actual - grid), 0, atol=0.01)
        for mode, drive in [("unit", np.ones(len(x))), ("calibrated", calibration[i])]:
            patterns = []
            for offset in range(0, 40, 5):
                index = np.rint(-d.b[i, frames + 2] + offset).astype(int) % 360
                movement, strength = network_run(
                    network, profiles[index], drive[:, None] * d.speed[i, j], None, "clean"
                )
                assert np.min(strength) > 0.125
                patterns.append(wrap(movement - drive * x))
            patterns = np.array(patterns)
            for animal in d.animals:
                use = d.ids[i] == animal
                prediction = np.zeros(len(i))
                for trial in np.unique(i[use]):
                    train = use & (i != trial)
                    test = i == trial
                    loss = np.mean(abs(wrap(patterns[:, train] - observed[train])), axis=1)
                    prediction[test] = patterns[loss.argmin(), test]
                error = observed[use]
                fitted = prediction[use]
                rows.append(
                    {
                        "fly": animal,
                        "model": model,
                        "drive": mode,
                        "n": sum(use),
                        "epg": mae(error),
                        "simulation": mae(fitted),
                        "corrected": mae(wrap(error - fitted)),
                        "same": mean(error * fitted > 0),
                        "corr": np.corrcoef(error, fitted)[0, 1],
                    }
                )
    save("return_aligned.csv", rows)


def main(path):
    data = load(path)
    rows, distributions, replays = [], [], []
    with np.load(input_path("continuous_replay.npz")) as cache:
        for source in ["angle", "speed"]:
            d = Windows(*data, speed_reference=source == "speed")
            validate(d, source, rows, distributions)
            replays.extend(replay(d, source, cache))
            if source == "speed":
                aligned_replay(d)
    save("return_transfer.csv", rows)
    save("return_distribution.csv", distributions)
    save("return_replay.csv", replays)


if __name__ == "__main__":
    main(sys.argv[1])
