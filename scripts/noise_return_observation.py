"""Forward control for a hidden fast state and the calcium readout.

Usage after noise_return_closure.py:
    python scripts/noise_return_observation.py Noorman2024.mat

At each exact return compare the model's *observed* phase increment with
the phase increment obtained by stopping the same model at both endpoints.
The first is computed along the uninterrupted trajectory with an illustrative
indicator filter, the published 11-frame smoother and the same +200 ms lag
as the data. The second uses unfiltered network states. The difference is
the signed transient one would expect if this observation model applied.
Comparing that prediction with the experimental residual is an explanatory
test, not an observation of a live animal's retained state.
"""

import sys
from collections import defaultdict

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import SEED, save
from noise_return import Windows, mae
from noise_return_memory import FRAME, RUN_IN, Returns, Tuned, interval, retain
from noise_return_persistence import fluorescence_phase

TAUS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
LAG = 2
STEPS = 20


def interpolate_phase(signal, index):
    row = np.arange(len(index))
    left = np.floor(index).astype(int)
    value = signal[row, left]
    return value + (index - left) * wrap(signal[row, left + 1] - value)


def simulated_pair(model, positions, initial, elapsed, steps):
    """Follow both the real path and a separate pair of virtual stops."""
    state = model.initial(initial)
    n = len(state)
    vector = np.empty(positions.shape, dtype=complex)
    last = np.floor(elapsed).astype(int) + RUN_IN
    fraction = elapsed - np.floor(elapsed)
    endpoint = np.empty_like(state)
    duration = np.full(n, FRAME)
    for frame, angle in enumerate(positions.T):
        # Conjugate so the phase has the same sign as the ball heading.
        vector[:, frame] = (state[:, :54] @ model.vector).conj()
        if frame == RUN_IN:
            start_state = state.copy()
        if frame + 1 == positions.shape[1]:
            break
        speed = (positions[:, frame + 1] - angle) / FRAME
        ends = last == frame
        if ends.any():
            copy = state[ends].copy()
            interval(model, copy, speed[ends], fraction[ends] * FRAME, steps)
            endpoint[ends] = copy
        interval(model, state, speed, duration, steps)
    assert (last + LAG + 6 < positions.shape[1]).all()
    results, rate = retain(model, (start_state, endpoint), steps)
    assert rate < 1e-4
    return vector, results[0], results[30]


def predict(data, ev, steps=STEPS):
    model = Tuned()
    g = ev.heldout_gain(data)
    elapsed = ev.end - ev.start
    degrees = np.random.default_rng(SEED).uniform(0, 360, len(elapsed))
    forecasts = defaultdict(lambda: np.full(len(elapsed), np.nan))
    order = np.argsort(elapsed)
    # Limit temporary arrays to the longest duration within this batch.
    for start in range(0, len(order), 128):
        rows = order[start : start + 128]
        frames = np.arange(-RUN_IN, int(np.ceil(elapsed[rows].max())) + LAG + 8)
        clock = ev.start[rows, None] + frames
        assert clock.min() >= 0 and clock.max() < data.p.shape[1]
        p = data.p[ev.record[rows, None], clock]
        position = g[rows, None] * (p - p[:, :1])
        vector, instant, retained = simulated_pair(
            model, position, degrees[rows], elapsed[rows], steps
        )
        ideal = np.exp(1j * np.deg2rad(position))
        forecasts["instant", "none"][rows] = instant
        forecasts["retained", "none"][rows] = retained
        forecasts["transient", "none"][rows] = wrap(instant - retained)
        for tau in TAUS:
            for name, z in (("tuned", vector), ("ideal", ideal)):
                phi = fluorescence_phase(z, tau)
                first = phi[:, RUN_IN + LAG]
                last = interpolate_phase(phi, elapsed[rows] + RUN_IN + LAG)
                observed = wrap(last - first)
                forecasts[name, tau][rows] = observed
                if name == "tuned":
                    forecasts["transient", tau][rows] = wrap(observed - retained)
    assert np.isfinite(list(forecasts.values())).all()
    return forecasts


def select_response_time(data, ev, forecasts):
    """Choose the calcium response on the other trials, once per held-out trial."""
    fly = data.ids[ev.record]
    predictions = np.stack([forecasts["transient", tau] for tau in TAUS])
    errors = abs(wrap(ev.error - predictions))
    selected = np.empty(len(fly))
    rows = []
    for trial in np.unique(ev.record):
        test = ev.record == trial
        train = (fly == data.ids[trial]) & ~test
        assert train.any()
        best = np.argmin(errors[:, train].mean(axis=1))
        selected[test] = predictions[best, test]
        rows.append(
            {
                "fly": data.ids[trial],
                "record": trial + 1,
                "training_events": train.sum(),
                "test_events": test.sum(),
                "chosen_filter_s": TAUS[best],
                "before": mae(ev.error[test]),
                "after": errors[best, test].mean(),
            }
        )
    forecasts["transient", "heldout"] = selected
    save("return_observation_folds.csv", rows)


def nearest_samples(data, ev):
    """Repeat the readout at acquired frames with almost equal ball headings."""
    fly = data.ids[ev.record]
    last = np.rint(ev.end).astype(int)
    net = data.p[ev.record, last] - data.p[ev.record, ev.start]
    actual = wrap(data.b[ev.record, last + LAG] - data.b[ev.record, ev.start + LAG])
    assert (data.r[ev.record, last + LAG] > data.cutoff).all()
    rows = []
    for tolerance in (0.1, 0.25, 0.5, 1.0, 2.0):
        for animal in np.unique(fly):
            m = (fly == animal) & (abs(net) <= tolerance)
            if m.any():
                rows.append(
                    {
                        "tolerance_deg": tolerance,
                        "fly": animal,
                        "events": m.sum(),
                        "ball_mae": mae(net[m]),
                        "interpolated_mae": mae(ev.error[m]),
                        "sampled_mae": mae(actual[m]),
                        "unit_gain_mae": mae(wrap(actual[m] - net[m])),
                    }
                )
    save("return_near_frame.csv", rows)


def summarize(data, ev, forecasts):
    fly = data.ids[ev.record]
    observed = ev.error
    speed = np.gradient(data.b, FRAME, axis=1)
    difference = ev.at(speed, ev.end + LAG) - speed[ev.record, ev.start + LAG]
    subsets = {
        "all": np.ones(len(fly), bool),
        "speed_gap_le_10": abs(difference) <= 10,
        "strong": ev.quality > 0.2,
    }
    rows = []
    for group, use in subsets.items():
        for animal in np.unique(fly[use]):
            m = use & (fly == animal)
            for (mechanism, tau), pred in forecasts.items():
                observed_mae = mae(observed[m])
                left = mae(wrap(observed[m] - pred[m]))
                rows.append(
                    {
                        "subset": group,
                        "fly": animal,
                        "events": m.sum(),
                        "signal": mechanism,
                        "filter_s": tau,
                        "experimental_mae": observed_mae,
                        "predicted_mae": mae(pred[m]),
                        "after_subtraction": left,
                        "reduction": observed_mae - left,
                        "same_direction": np.mean(pred[m] * observed[m] > 0),
                    }
                )
    save("return_observation.csv", rows)


def main(path):
    data = Windows(*load(path))
    ev = Returns.read(data)
    nearest_samples(data, ev)
    forecasts = predict(data, ev)
    select_response_time(data, ev, forecasts)
    summarize(data, ev, forecasts)


if __name__ == "__main__":
    main(sys.argv[1])
