"""Compare fixed lag and exponential response on the same exact returns.

Run after noise_return_closure.py with Noorman2024.mat as the argument.
All errors are circular degrees. Baseline and dynamic models use the same
gain unless explicitly refitted on synchronous training windows.
"""

import sys

import numpy as np
from noise_behavior import load, wrap
from noise_delay import observed
from noise_mechanisms import save
from noise_return import Windows, gain
from noise_return_memory import Returns
from noise_speed_decay import gain_for_trials
from noise_summary import column, select
from scipy.signal import lfilter


def response(position, tau):
    # Exact under the same piecewise-constant velocity as the stop analysis.
    decay = np.exp(-0.1 / tau)
    speed = np.diff(position, axis=1, prepend=position[:, :1]) * 10
    filtered = lfilter([1 - decay], [1, -decay], speed, axis=1)
    return position - tau * filtered


def synchronous_gain(d, ev, angle):
    t = d.t
    x = angle[:, t + 20] - angle[:, t]
    y = d.b[:, t + 20] - d.b[:, t]
    good = (d.r[:, t] > d.cutoff) & (d.r[:, t + 20] > d.cutoff) & (abs(d.x) >= 10)
    result = np.empty(len(ev.start))
    for fold in range(5):
        outside = (t + 20 < 2400 * fold - 200) | (t >= 2400 * (fold + 1) + 200)
        fitted = gain(x, y, good & outside)
        use = ev.start // 2400 == fold
        result[use] = fitted[ev.record[use]]
    return result


def displacement(angle, ev, scale, lag=0, smooth=True):
    # Pad both endpoints for the 11-frame symmetric smoothing window.
    offsets = np.arange(-9, int(np.ceil(max(ev.end - ev.start))) + 10)
    # Only unused padding on shorter events can extend beyond the trial.
    assert np.all(ev.end + 5 - lag <= angle.shape[1] - 1)
    clock = np.minimum(ev.start[:, None] + offsets - lag, angle.shape[1] - 1)
    samples = angle[ev.record[:, None], clock]
    phase = (samples - samples[:, :1]) * scale[:, None]
    if smooth:
        phase = observed(np.exp(1j * np.deg2rad(phase)), 0)
    at = ev.end - ev.start + 9
    index = np.floor(at).astype(int)
    row = np.arange(len(index))
    end = phase[row, index] + (at - index) * (phase[row, index + 1] - phase[row, index])
    return wrap(end - phase[:, 9])


def main(path):
    d = Windows(*load(path))
    ev = Returns.read(d)
    fly = d.ids[ev.record]
    records = [
        r for r in select("return_crossings", dataset="angle") if np.isfinite(float(r["e2"]))
    ]
    sync = column(records, "e0")
    np.testing.assert_allclose(ev.error, column(records, "e2"))
    ok = np.isfinite(sync)
    np.testing.assert_allclose(
        sync[ok], wrap(ev.at(d.b, ev.end) - d.b[ev.record, ev.start])[ok], atol=1e-7
    )
    theta = response(d.p, 0.2)
    block = ev.heldout_gain(d)
    predictions = {}
    for name, scale in [("block", block), ("trials", gain_for_trials(d)[ev.record])]:
        predictions[name + "_fixed"] = displacement(d.p, ev, scale, 2, False)
        predictions[name + "_fixed_smooth"] = displacement(d.p, ev, scale, 2)
        predictions[name + "_dynamic"] = displacement(theta, ev, scale, smooth=False)
        predictions[name + "_dynamic_smooth"] = displacement(theta, ev, scale)
    predictions["refit_dynamic_smooth"] = displacement(theta, ev, synchronous_gain(d, ev, theta))
    for tau in (0.1, 0.15, 0.25, 0.3):
        predictions[f"tau_{tau}"] = displacement(response(d.p, tau), ev, block)
    errors = {"aligned": abs(ev.error), "raw": abs(sync)}
    errors.update({name: abs(wrap(sync - pred)) for name, pred in predictions.items()})
    # Compare the original +2-frame observation to the model at those same frames.
    errors["dynamic_at_aligned_frames"] = abs(
        wrap(ev.error - displacement(theta, ev, block, lag=-2))
    )
    errors["fixed_smooth_at_aligned_frames"] = abs(wrap(ev.error - displacement(d.p, ev, block)))
    rows = []
    for sample, keep in [
        ("shared", ok),
        ("all_aligned", np.ones(len(ok), bool)),
        (
            "common_cv",
            (column(records, "common") == 1) & (column(records, "learned_delay_frames") >= 0),
        ),
    ]:
        for animal in d.animals:
            use = keep & (fly == animal)
            row = {"sample": sample, "fly": animal, "n": use.sum()}
            for name, values in errors.items():
                if np.isfinite(values[use]).all():
                    row[name] = values[use].mean()
            rows.append(row)
        print(sample, sum(r["n"] for r in rows[-8:]))
        for key in rows[-1]:
            if key in errors:
                print(key, round(np.median([r[key] for r in rows[-8:]]), 4))
    save("return_observation_simple.csv", rows)
    print("paired differences, positive means lower error for dynamic")
    for key in ("aligned", "block_fixed_smooth", "trials_fixed_smooth"):
        model = "trials_dynamic_smooth" if key.startswith("trials") else "block_dynamic_smooth"
        delta = np.array([r[key] - r[model] for r in rows[:8]])
        print(key, delta.round(3), np.median(delta))


if __name__ == "__main__":
    main(sys.argv[1])
