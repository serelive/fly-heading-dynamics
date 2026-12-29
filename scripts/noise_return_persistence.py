"""Test transient readout hypotheses without equating ball and brain directions.

Run from the project root after noise_return_closure.py:
    python scripts/noise_return_persistence.py Noorman2024.mat epg_basnak

An earlier and a later readout bracket each original excursion. The outer pair
has exactly zero net rotation as well, but may start anywhere on the ball.
All times in the index arrays are in units of a 100 ms sample.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save
from noise_return import Windows, gain, mae
from noise_return_external import load_cue
from noise_return_memory import Returns, Tuned
from scipy.io import loadmat
from scipy.signal import lfilter, savgol_filter


def outer_times(data, ev, gap, limit=80):
    """Find the first valid geometric crossing in [end + gap, end + limit].

    Choose using the ball alone and before any fluorescence quality tests.
    """
    left = ev.start - gap
    target = data.p[ev.record, left]
    frames = np.floor(ev.end).astype(int)[:, None] + np.arange(gap, limit + 2)
    signal = data.p[ev.record[:, None], frames.clip(max=data.p.shape[1] - 1)] - target[:, None]
    dx = np.diff(signal, axis=1)
    frac = np.divide(-signal[:, :-1], dx, out=np.full_like(dx, np.nan), where=dx != 0)
    times = frames[:, :-1] + frac
    delay = times - ev.end[:, None]
    eligible = (frac >= 0) & (frac <= 1) & (delay >= gap - 1e-8) & (delay <= limit + 1e-8)
    first = np.argmax(eligible, axis=1)
    right = times[np.arange(len(left)), first]
    ok = eligible.any(axis=1) & (right < data.p.shape[1] - 10) & (left >= 5)
    right = np.where(ok, right, ev.end)
    np.testing.assert_allclose(ev.at(data.p, right)[ok], target[ok], atol=1e-7, rtol=0)
    assert np.all(right[ok] - ev.end[ok] >= gap - 1e-8)
    return ok, left, right


def pair_quality(data, ev, left, right, lag=2):
    last = np.floor(right).astype(int) + lag
    return np.minimum.reduce(
        [data.r[ev.record, left + lag], data.r[ev.record, last], data.r[ev.record, last + 1]]
    )


def differences(ev, signal, left, right, lag=2):
    return wrap(ev.at(signal, right + lag) - signal[ev.record, left + lag])


def comparisons(ev, use):
    """Distant controls with the same trial and initial turn direction."""
    candidates = {}
    for idx in np.flatnonzero(use):
        mask = use & (ev.record == ev.record[idx]) & (ev.sign == ev.sign[idx])
        distant = np.flatnonzero(mask & (abs(ev.start - ev.start[idx]) >= 300))
        if distant.size:
            candidates[idx] = distant
    return candidates


def disjoint(ev, usable, left, right):
    selected = np.zeros_like(usable)
    last = {}
    # 1.5 s also separates the underlying 11-frame smoothers and fractional endpoints.
    for j in np.flatnonzero(usable):
        rec = ev.record[j]
        if left[j] >= last.get(rec, -100) + 15:
            selected[j] = True
            last[rec] = right[j]
    return selected


def assess(fly, pairs, inside, outside, test, seconds, lag, model="EPG", tau=None):
    """If the inner residual persists it should help predict the outer displacement."""
    indices = np.array(list(pairs), dtype=int)
    control = np.array([np.mean(inside[j] * outside[pairs[j]] > 0) for j in pairs])
    control_mae = np.array([mae(wrap(outside[pairs[j]] - inside[j])) for j in pairs])
    # Hold the prediction target fixed. Give every target equal weight even
    # when the number of eligible predictions from distant events differs.
    distant = np.array([mae(wrap(outside[j] - inside[pairs[j]])) for j in pairs])
    rows = []
    for animal in np.unique(fly[indices]):
        mask = fly[indices] == animal
        j = indices[mask]
        base = mae(outside[j])
        predicted = mae(wrap(outside[j] - inside[j]))
        agreement = np.mean(inside[j] * outside[j] > 0)
        shuffled = np.mean(control[mask])
        rows.append(
            {
                "source": model,
                "filter_s": tau,
                "test": test,
                "gap_s": seconds,
                "lag_s": lag / 10,
                "fly": animal,
                "events": len(j),
                "inner_mae": mae(inside[j]),
                "outer_mae": base,
                "using_inner_mae": predicted,
                "improvement": base - predicted,
                "control_mae": np.mean(control_mae[mask]),
                "distant_improvement": base - np.mean(distant[mask]),
                "same": agreement,
                "shuffled": shuffled,
                "excess": agreement - shuffled,
            }
        )
    return rows


def fluorescence_phase(vectors, tau):
    """Filter the first harmonic before taking its angle, just as for ROI data."""
    decay = np.exp(-0.1 / tau) if tau else 0
    base = vectors[:, :1]
    indicator = base + lfilter([1 - decay], [1, -decay], vectors - base, axis=1)
    vector = savgol_filter(indicator.real, 11, 3, axis=1)
    vector = vector + 1j * savgol_filter(indicator.imag, 11, 3, axis=1)
    return np.angle(vector, deg=True)


def filter_predictions(data, ev, left, right):
    """Hypothetical exact integrator, causal exponential indicator and known smoother.

    Use a separate gain per held-out block and trial. Unused boundaries are
    clipped and initialized to the earliest available direction. A 10 s history
    is included when available. The burn-in check excludes all truncated cases.
    """
    g = ev.heldout_gain(data)
    begin = left - 100
    count = int(np.ceil(np.max(right - begin))) + 11
    frames = (begin[:, None] + np.arange(count)).clip(0, data.p.shape[1] - 1)
    p = data.p[ev.record[:, None], frames]
    ideal = np.exp(1j * np.deg2rad((p - p[:, :1]) * g[:, None]))
    row = np.arange(len(g))

    def sample(signal, at):
        idx = at - begin + 2
        k = np.floor(idx).astype(int)
        x = signal[row, k]
        return x + (idx - k) * wrap(signal[row, k + 1] - x)

    for tau in (0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        phi = fluorescence_phase(ideal, tau)
        inner = wrap(sample(phi, ev.end) - sample(phi, ev.start))
        outer = wrap(sample(phi, right) - sample(phi, left))
        yield tau, inner, outer


def nested(data, ev, source):
    rows, sample = [], []
    fly = data.ids[ev.record]
    for gap in (15, 20, 25, 30):
        found, left, right = outer_times(data, ev, gap)
        q = pair_quality(data, ev, left, right)
        good = found & (q > 0.125)
        outside = differences(ev, data.b, left, right)
        primary = comparisons(ev, good)
        rows += assess(fly, primary, ev.error, outside, source, gap / 10, 2)
        if gap != 20 or source != "angle":
            continue
        for j, matches in primary.items():
            sample.append(
                {
                    "fly": fly[j],
                    "record": ev.record[j] + 1,
                    "outer_start": left[j],
                    "start": ev.start[j],
                    "end": ev.end[j],
                    "outer_end": right[j],
                    "outgoing_sign": ev.sign[j],
                    "inner": ev.error[j],
                    "outer": outside[j],
                    "controls": len(matches),
                    "control_same": np.mean(ev.error[j] * outside[matches] > 0),
                }
            )
        variants = {
            "nonoverlap": disjoint(ev, good, left, right),
            "strong": good & (q > 0.2) & (ev.quality > 0.2),
            "full_history": good & (left >= 100),
        }
        for name, selection in variants.items():
            rows += assess(fly, comparisons(ev, selection), ev.error, outside, name, 2, 2)
        common = good.copy()
        for lag in range(5):
            common &= pair_quality(data, ev, ev.start, ev.end, lag) > 0.125
            common &= pair_quality(data, ev, left, right, lag) > 0.125
        controls = comparisons(ev, common)
        for lag in range(5):
            a = differences(ev, data.b, ev.start, ev.end, lag)
            b = differences(ev, data.b, left, right, lag)
            rows += assess(fly, controls, a, b, "common_lag", 2, lag)
        for tau, inner, outer in filter_predictions(data, ev, left, right):
            rows += assess(fly, primary, inner, outer, source, 2, 2, "indicator", tau)
            rows += assess(
                fly,
                primary,
                wrap(ev.error - inner),
                wrap(outside - outer),
                source,
                2,
                2,
                "corrected",
                tau,
            )
    if sample:
        save("return_nested_events.csv", sample)
    return rows


def cross_predict(x, outcome, groups):
    """Learn a common endpoint correction on other flies, with zero intercept.

    Antisymmetry is enforced: swapping the endpoint order reverses the prediction.
    No information about the absolute E-PG phase or intervening path is supplied.
    """
    prediction = np.zeros_like(outcome)
    for group in np.unique(groups):
        fit = groups != group
        design = x / np.maximum(x[fit].std(0), 1e-8)
        train = design[fit]
        penalty = 0.03 * len(train) * np.eye(x.shape[1])
        coeff = np.linalg.solve(train.T @ train + penalty, train.T @ outcome[fit])
        prediction[~fit] = design[~fit] @ coeff
    return prediction


def endpoint_test(path, data, ev):
    """Can motion and transient shape at the two endpoints remove the excursion residual?"""
    raw = loadmat(path, simplify_cells=True)["DarkData"]
    signal = raw["ROI_Data_Dfof"]
    angles = raw["WedgeCenters"]
    fly = data.ids[ev.record]

    def delta(x, lag=2):
        return ev.at(x, ev.end + lag) - x[ev.record, ev.start + lag]

    def harmonic(k):
        return np.einsum("i,ijt->tj", np.exp(1j * k * angles), signal)

    z = harmonic(1)
    np.testing.assert_allclose(wrap(-np.angle(z, deg=True) - data.b), 0, atol=1e-8)
    # Relative Fourier harmonics are independent of an overall rotation and rescaling.
    # Real and imaginary parts describe symmetric and asymmetric components.
    shape = [delta(data.r)]
    for order in (2, 3):
        normalized = harmonic(order) * (z.conj() / abs(z)) ** order / abs(z)
        shape.extend((delta(normalized.real), delta(normalized.imag)))
    speed = delta(np.gradient(data.b, 0.1, axis=1))
    changes = np.column_stack([speed, *shape])
    ball = np.gradient(data.p, 0.1, axis=1)
    # A short history centred around behaviour. Positive offsets allow offline
    # corrections for the two-sided smoothing applied to fluorescence.
    history = np.column_stack([delta(ball, lag) for lag in range(-5, 3)])
    e = ev.error
    residual = {
        "PVA": e,
        "model_speed_approx": wrap(e + Tuned().tau_eff * speed),
        "speed_fit": wrap(e - cross_predict(speed[:, None], e, fly)),
        "shape_fit": wrap(e - cross_predict(np.column_stack(shape), e, fly)),
        "speed_shape_fit": wrap(e - cross_predict(changes, e, fly)),
        "ball_fit": wrap(e - cross_predict(history, e, fly)),
        "joint_fit": wrap(e - cross_predict(np.column_stack([changes, history]), e, fly)),
    }
    rows = []
    speed_at_crossing = abs(ev.at(data.v, ev.end))
    for animal in data.animals:
        which = fly == animal
        for test, err in residual.items():
            rows.append(
                {
                    "fly": animal,
                    "method": test,
                    "n": which.sum(),
                    "mae": mae(err[which]),
                    "reduction": mae(e[which]) - mae(err[which]),
                    "moving_over_5_dps": np.sum(speed_at_crossing[which] > 5),
                    "median_abs_speed": np.median(speed_at_crossing[which]),
                }
            )
    save("return_endpoint_readout.csv", rows)


def cue_test(folder):
    """Independent PB recordings. Compare no cue, dim cue and bright cue.

    Primary analysis uses two exact returns. The secondary analysis extends
    by a fixed time and accounts for extra turns. Report each fly separately
    to keep the pairing and any small sample counts visible.
    """
    signals = [load_cue(folder / f"{n:02}.npz", "vm") for n in range(1, 16)]
    p, b, r, _, block, cue = [np.stack(values) for values in zip(*signals, strict=True)]
    data = SimpleNamespace(ids=np.arange(1, len(signals) + 1), p=p, b=b, r=r)
    ev = Returns.read(data, "cue")
    i = ev.record
    cue_index = cue[i, ev.start]
    segment = block[i, ev.start]
    rows = []
    held_out = np.full(len(i), np.nan)
    t = np.arange(30, p.shape[1] - 30)
    for trial in np.unique(i):
        delta = p[trial, t + 20] - p[trial, t]
        response = b[trial, t + 22] - b[trial, t + 2]
        quality = (r[trial, t + 2] > 0.5) & (r[trial, t + 22] > 0.5)
        within = (block[trial, t] > 0) & (block[trial, t] == block[trial, t + 22])
        for part in np.unique(segment[i == trial]):
            test = (i == trial) & (segment == part)
            same_cue = cue[trial, t] == cue_index[test][0]
            train = within & quality & (abs(delta) >= 10) & same_cue & (block[trial, t] != part)
            if train.sum() >= 25:
                held_out[test] = gain(delta, response, train)

    def record(name, gap, valid, outer):
        for trial in np.unique(i[valid]):
            for condition in (1, 2, 3):
                use = valid & (i == trial) & (cue_index == condition)
                if not use.any():
                    continue
                x, y = ev.error[use], outer[use]
                rows.append(
                    {
                        "test": name,
                        "gap_s": gap / 10,
                        "fly": trial + 1,
                        "cue": condition,
                        "events": use.sum(),
                        "inner_mae": mae(x),
                        "outer_mae": mae(y),
                        "using_inner_mae": mae(wrap(y - x)),
                        "improvement": mae(y) - mae(wrap(y - x)),
                        "same": np.mean(x * y > 0),
                    }
                )

    def usable(left, right):
        within = (block[i, left] == segment) & (block[i, np.ceil(right).astype(int) + 2] == segment)
        return within & (pair_quality(data, ev, left, right) > 0.5)

    for gap in (15, 20, 25, 30):
        found, left, right = outer_times(data, ev, gap)
        exact = found & usable(left, right)
        outer = differences(ev, b, left, right)
        record("exact", gap, exact, outer)
        if gap == 20:
            record("exact_disjoint", gap, disjoint(ev, exact, left, right), outer)
        right = ev.end + gap
        fixed = usable(left, right)
        net = ev.at(p, right) - p[i, left]
        displacement = differences(ev, b, left, right)
        record("fixed_unit", gap, fixed, wrap(displacement - net))
        valid = fixed & np.isfinite(held_out)
        corrected = wrap(displacement - held_out * net)
        record("fixed_heldout", gap, valid, corrected)
        if gap == 20:
            record("fixed_disjoint", gap, disjoint(ev, valid, left, right), corrected)
            strong = (ev.quality > 0.65) & (pair_quality(data, ev, left, right) > 0.65)
            record("fixed_strong", gap, valid & strong, corrected)
    save("return_nested_cues.csv", rows)


def main(path, folder):
    data = load(path)
    angle = Windows(*data)
    events = Returns.read(angle)
    endpoint_test(path, angle, events)
    rows = nested(angle, events, "angle")
    from_speed = Windows(*data, speed_reference=True)
    rows += nested(from_speed, Returns.read(from_speed, "speed"), "speed")
    save("return_nested.csv", rows)
    cue_test(folder)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
