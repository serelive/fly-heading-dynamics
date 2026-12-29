"""Leave one recording out within each fly. Run after noise_return_closure.py.

python scripts/noise_delay.py CACHE/Noorman2024.mat
All time indices are in 100 ms samples. The simulator only consumes ball angles.
"""

import hashlib
import sys

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save
from noise_paths import output_path
from noise_return import Windows
from noise_return_memory import Returns, Tuned, interval
from scipy.signal import lfilter, savgol_filter


def circuit(d):
    # Per-fly input gain from the four training trials, fixed for each replay.
    gains = np.zeros(len(d.ids))
    for trial, fly in enumerate(d.ids):
        train = (d.ids == fly) & (np.arange(len(d.ids)) != trial)
        if fly in d.animals:
            gains[trial] = np.median(d.g[train])
    key = hashlib.sha256(d.p.tobytes() + gains.tobytes()).hexdigest()
    path = output_path("delay_circuit.npz")
    if path.exists():
        with np.load(path) as data:
            if str(data["key"]) == key:
                return data["vector"]
    model = Tuned()
    state = model.initial(np.zeros(len(gains)))
    z = np.empty(d.p.shape, complex)
    dt = np.full(len(gains), 0.1)
    for k in range(d.p.shape[1]):
        z[:, k] = (state[:, :54] @ model.vector).conj()
        if k + 1 < d.p.shape[1]:
            interval(model, state, gains * np.diff(d.p[:, k : k + 2], axis=1).ravel() * 10, dt, 20)
    np.savez_compressed(path, key=key, vector=z)
    return z


def stops(d, threshold):
    i, t = np.where((abs(d.v[:, 1:]) <= threshold) & (abs(d.v[:, :-1]) > threshold))
    t += 1
    ok = (t >= 30) & (t + 25 < d.p.shape[1]) & np.isin(d.ids[i], d.animals)
    i, t = i[ok], t[ok]
    ok = abs(d.v[i[:, None], t[:, None] + np.arange(11)]).max(1) <= threshold
    ok &= abs(d.p[i, t] - d.p[i, t - 5]) >= 20
    for offset in (0, 2, 10):
        ok &= d.r[i, t + offset] > 0.125
    return i[ok], t[ok]


def history(p, i, t):
    return p[i[:, None], t[:, None] - np.arange(16)]


def frozen(p, i, t, lag):
    return p[i[:, None], t[:, None] + np.minimum(lag - np.arange(16), 0)]


def fit_kernel(x, y):
    # Signed FIR is an empirical benchmark. Ridge regularization controls collinearity.
    gram = x.T @ x
    ridge = 0.01 * np.trace(gram) / len(gram)
    return np.linalg.solve(gram + ridge * np.eye(len(gram)), x.T @ y)


def pure_delay(x, y):
    weights = (x.T @ y) / np.maximum(np.sum(x * x, axis=0), 1e-9)
    weights = np.clip(weights, 0, 2)
    residual = abs(wrap(y[:, None] - x * weights))
    best = np.argmin(residual.mean(0))
    return best, weights[best]


def observed(z, tau):
    decay = np.exp(-0.1 / tau) if tau else 0
    filtered = lfilter([1 - decay], [1, -decay], z, axis=-1)
    smooth = savgol_filter(filtered.real, 11, 3) + 1j * savgol_filter(filtered.imag, 11, 3)
    return np.rad2deg(np.unwrap(np.angle(smooth), axis=-1))


def change(signal, a, b):
    clock = np.arange(len(signal))
    return np.interp(b, clock, signal) - np.interp(a, clock, signal)


def run(d, ev, z, threshold):
    i, t = stops(d, threshold)
    stopped = virtual_stops(d, i, t)
    rows = []
    params = []
    for trial in np.flatnonzero(np.isin(d.ids, d.animals)):
        evaluate_trial(d, ev, z, i, t, stopped, trial, params, rows)
    return params, rows


def evaluate_trial(d, ev, z, i, t, stopped, trial, params, rows):
    fly = d.ids[trial]
    train = np.flatnonzero((d.ids == fly) & (np.arange(len(d.ids)) != trial))
    use = d.ids[i] != fly
    test = t[i == trial]
    stop_z = stopped[i == trial]
    past = frozen(d.p, i[use], t[use], 0)
    st_x = np.vstack([frozen(d.p, i[use], t[use], k) - past for k in (1, 2, 3, 5, 10)])
    st_y = np.concatenate(
        [wrap(d.b[i[use], t[use] + k] - d.b[i[use], t[use]]) for k in (1, 2, 3, 5, 10)]
    )
    # Each training animal contributes equal weight regardless of its number of stops.
    animals = np.tile(d.ids[i[use]], 5)
    weights = np.array([1 / np.sqrt((animals == animal).sum()) for animal in animals])
    st_x = st_x * weights[:, None]
    st_y = st_y * weights
    stop_kernel = fit_kernel(st_x, st_y)
    stop_lag, stop_gain = pure_delay(st_x, st_y)
    # Learn the response on ordinary half-second movements, independently of stop labels.
    a, b = np.where((d.r[train, 30:-30] > 0.125) & (d.r[train, 35:-25] > 0.125))
    rec = train[a]
    b += 30
    x = history(d.p, rec, b + 5) - history(d.p, rec, b)
    y = wrap(d.b[rec, b + 5] - d.b[rec, b])
    lag, gain = pure_delay(x, y)
    kernel = fit_kernel(x, y)
    # Filter and shift the trajectory. The symmetric smoother models offline processing.
    g = np.median(d.g[train])
    errors = []
    for tau in (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        phi = observed(np.exp(1j * np.deg2rad(g * d.p[train])), tau)
        for delay in range(6):
            residual = wrap(y - (phi[a, b + 5 - delay] - phi[a, b - delay]))
            errors.append((np.mean(abs(residual)), tau, delay))
    _, tau, delay = min(errors)
    _, fixed_tau, _ = min(item for item in errors if item[2] == 0)
    params.append(
        dict(
            fly=fly,
            record=trial + 1,
            stops=len(test),
            lag=lag,
            gain=gain,
            stop_lag=stop_lag,
            stop_gain=stop_gain,
            tau=tau,
            extra_frames=delay,
            fixed_tau=fixed_tau,
            **{f"w{k}": v for k, v in enumerate(kernel)},
        )
    )
    phase = observed(z[trial], tau)
    smooth = observed(z[trial], fixed_tau)
    network = np.rad2deg(np.unwrap(np.angle(z[trial])))

    def score(group, start, end, actual, X, window=None):
        preds = {
            "zero": np.zeros(len(actual)),
            "fixed_200ms": g * X[:, 2],
            "unshifted": g * X[:, 0],
            "delay": gain * X[:, lag],
            "stop_delay": stop_gain * X[:, stop_lag],
            "fir": X @ kernel,
            "stop_fir": X @ stop_kernel,
        }
        if window is not None:
            good, first, last = window
            # Assume the input remains zero after stop onset for the network.
            for name, signal, shift in [
                ("network", np.rad2deg(np.unwrap(np.angle(stop_z), axis=1)), 0),
                ("calcium", observed(stop_z, fixed_tau), 0),
                ("network_delay", observed(stop_z, tau), delay),
            ]:
                preds[name] = signal[good, 20 + last - shift] - signal[good, 20 + first - shift]
        else:
            preds["network"] = change(network, start, end)
            preds["calcium"] = change(smooth, start, end)
            preds["network_delay"] = change(phase, start - delay, end - delay)
        for j, value in enumerate(actual):
            rows.append(
                dict(
                    fly=fly,
                    record=trial + 1,
                    group=group,
                    frame=start[j],
                    actual=value,
                    **{name: wrap(values[j]) for name, values in preds.items()},
                )
            )

    idx = np.full(len(test), trial)
    for first, last in [(0, 2), (0, 5), (0, 10), (2, 10), (5, 10)]:
        good = (d.r[trial, test + first] > 0.125) & (d.r[trial, test + last] > 0.125)
        times = test[good]
        which = idx[good]
        X = frozen(d.p, which, times, last) - frozen(d.p, which, times, first)
        score(
            f"stop_{first}_{last}",
            times + first,
            times + last,
            wrap(d.b[trial, times + last] - d.b[trial, times + first]),
            X,
            (good, first, last),
        )
    ret = ev.record == trial
    left = ev.start[ret] + 2
    right = ev.end[ret] + 2
    X = np.column_stack([change(d.p[trial], left - k, right - k) for k in range(16)])
    score("return", left, right, ev.error[ret], X)
    starts = np.arange(30, d.p.shape[1] - 30, 5)
    valid = (d.r[trial, starts] > 0.125) & (d.r[trial, starts + 5] > 0.125)
    starts = starts[valid]
    ids = np.full(len(starts), trial)
    X = history(d.p, ids, starts + 5) - history(d.p, ids, starts)
    score("moving", starts, starts + 5, wrap(d.b[trial, starts + 5] - d.b[trial, starts]), X)


def virtual_stops(d, i, t):
    model = Tuned()
    state = model.initial(np.zeros(len(i)))
    gains = np.array(
        [np.median(d.g[(d.ids == d.ids[j]) & (np.arange(len(d.ids)) != j)]) for j in i]
    )
    dt = np.full(len(i), 0.1)
    z = np.empty((len(i), 41), complex)
    for k in range(-20, 21):
        z[:, k + 20] = (state[:, :54] @ model.vector).conj()
        speed = 10 * gains * (d.p[i, t + k + 1] - d.p[i, t + k]) if k < 0 else np.zeros(len(i))
        interval(model, state, speed, dt, 20)
    return z


def summarize(rows):
    summary = []
    for group in sorted({r["group"] for r in rows}):
        for fly in sorted({r["fly"] for r in rows}):
            sample = [r for r in rows if r["group"] == group and r["fly"] == fly]
            y = np.array([r["actual"] for r in sample])
            for name in list(rows[0])[5:]:
                pred = np.array([r[name] for r in sample])
                delta = wrap(y - pred)
                summary.append(
                    {
                        "group": group,
                        "fly": fly,
                        "n": len(y),
                        "model": name,
                        "mae": abs(delta).mean(),
                        "rmse": np.sqrt(np.mean(delta**2)),
                        "direction": np.mean(pred * y > 0),
                        "corr": np.corrcoef(pred, y)[0, 1] if np.std(pred) > 1e-8 else np.nan,
                    }
                )
    return summary


def main(path):
    d = Windows(*load(path))
    ev = Returns.read(d)
    z = circuit(d)
    for threshold in [5, 10]:
        params, rows = run(d, ev, z, threshold)
        save(f"return_observation_delay_{threshold}_params.csv", params)
        save(f"return_observation_delay_{threshold}_scores.csv", summarize(rows))
        save(
            f"return_observation_delay_{threshold}_events.csv",
            [r for r in rows if r["group"] != "moving"],
        )


if __name__ == "__main__":
    main(sys.argv[1])
