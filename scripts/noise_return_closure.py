"""First passage back to the exact initial bearing, with no fitted gain in the outcome.

Usage: noise_return_closure.py Noorman2024.mat epg_basnak
All series are in degrees and sampled every 100 ms. Behaviour alone defines
the excursions. We linearly interpolate the return time and neural readout.
"""

import sys
from pathlib import Path

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save
from noise_return import Windows, gain, mae, mean
from noise_return_external import load_cue

LAGS = np.arange(5)
BLOCK = 2400


def crossings(position, threshold=30, maximum=80):
    """First crossing after departing the start. Retain the earliest eligible disjoint events."""
    t = np.arange(32, len(position) - maximum - 6)
    steps = np.arange(1, maximum + 1)
    delta = position[t[:, None] + steps] - position[t, None]
    sign = np.sign(delta[:, 0])
    path = delta * sign[:, None]
    # If no crossing occurs, argmax is zero and the peak below is zero as well.
    stop = np.argmax(path <= 0, axis=1) + 1
    peak = np.max(np.where(steps < stop[:, None], path, 0), axis=1)
    # Accumulate to the last pre-crossing frame and include only the fraction back to zero.
    distance = abs(np.diff(path, prepend=0, axis=1))
    total = np.sum(distance * (steps < stop[:, None]), axis=1)
    total += path[np.arange(len(t)), np.maximum(0, stop - 2)]
    keep = (peak >= threshold) & (2 * peak >= 0.7 * total)
    last = -1
    for j in np.flatnonzero(keep):
        start = t[j]
        end = start + stop[j]
        if start <= last:
            continue
        fraction = (position[start] - position[end - 1]) / (position[end] - position[end - 1])
        elapsed = (end - 1 + fraction - start) / 10
        if elapsed < 0.5:
            continue
        assert 0 < fraction <= 1
        assert (
            abs((1 - fraction) * position[end - 1] + fraction * position[end] - position[start])
            < 1e-7
        )
        last = end
        yield start, end, fraction, elapsed, sign[j], peak[j], total[j]


def train_delays(position, phase, quality, cutoff, block, cue):
    """Pick one delay per condition and held-out 4-min interval from other movements.

    The comparison uses an identical set at all five delays. All calibration
    windows stay inside one cue block, with margins for smoothing and interpolation.
    """
    start = np.arange(30, len(phase) - 30)
    end = start + 20
    net = position[end] - position[start]
    travel = np.cumsum(abs(np.diff(position, prepend=position[0])))
    times = start[None, :] + LAGS[:, None]
    response = phase[times + 20] - phase[times]
    good = (block[start] == block[end + 4]) & (cue[start] > 0)
    good &= (abs(net) >= 10) & (travel[end] - travel[start] > 60)
    good &= np.all((quality[times] > cutoff) & (quality[times + 20] > cutoff), axis=0)
    result = {}
    for condition in np.unique(cue[start[good]]):
        fit = good & (cue[start] == condition)
        for fold in range(5):
            train = fit & ((end + 12 < fold * BLOCK) | (start - 10 >= (fold + 1) * BLOCK))
            if train.sum() < 25:
                continue
            slope = gain(net, response, train)
            error = wrap(response[:, train] - slope[:, None] * net[train])
            result[condition, fold] = int(np.argmin(np.mean(abs(error), axis=1)))
    return result


def events(dataset, fly, record, position, phase, quality, cutoff, block, cue):
    delays = train_delays(position, phase, quality, cutoff, block, cue)
    for a, b, fraction, elapsed, sign, peak, total in crossings(position):
        if not block[a] or block[a] != block[b + 4]:
            continue
        fold = a // BLOCK
        inside = a - 10 >= fold * BLOCK and b + 12 < (fold + 1) * BLOCK
        lag = delays.get((cue[a], fold), -1) if inside else -1
        start = a + LAGS
        end = b + LAGS
        displacement = phase[end - 1] + fraction * (phase[end] - phase[end - 1]) - phase[start]
        errors = wrap(displacement)
        endpoint = np.minimum.reduce([quality[start], quality[end - 1], quality[end]])
        if not np.any(endpoint > cutoff):
            continue
        row = {
            "dataset": dataset,
            "fly": fly,
            "record": record,
            "cue": cue[a],
            "frame": a,
            "crossing_frame": b - 1 + fraction,
            "duration": elapsed,
            "sign": sign,
            "excursion": peak,
            "travel": total,
            "min_quality": quality[a + 2 : b + 3].min(),
            "learned_delay_frames": lag,
            "common": int(np.min(endpoint) > cutoff),
        }
        for shift in LAGS:
            row[f"e{shift}"] = errors[shift] if endpoint[shift] > cutoff else np.nan
        row["ecv"] = row[f"e{lag}"] if lag >= 0 else np.nan
        yield row


def summarize(rows):
    output = []
    for dataset, fly, cue in sorted({(r["dataset"], r["fly"], r["cue"]) for r in rows}):
        group = [r for r in rows if r["dataset"] == dataset and r["fly"] == fly and r["cue"] == cue]
        for test in ["all", "strong", "two_seconds", "common_cv"]:
            use = group
            if test == "strong":
                use = [r for r in group if r["min_quality"] > (0.65 if dataset == "cue" else 0.2)]
            elif test == "two_seconds":
                use = [r for r in group if 1.5 <= r["duration"] < 3]
            elif test == "common_cv":
                use = [r for r in group if r["common"] and r["learned_delay_frames"] >= 0]
            for lag in [*LAGS, "cv"]:
                data = [r for r in use if np.isfinite(r[f"e{lag}"])]
                if not data:
                    continue
                err = np.array([r[f"e{lag}"] for r in data])
                aligned = err * np.array([r["sign"] for r in data])
                output.append(
                    {
                        "dataset": dataset,
                        "fly": fly,
                        "cue": cue,
                        "test": test,
                        "lag": lag,
                        "n": len(data),
                        "mae": mae(err),
                        "bias": mean(aligned),
                        "positive": mean(aligned > 0),
                        "over30": mean(abs(err) > 30),
                        "duration": np.median([r["duration"] for r in data]),
                        "excursion": np.median([r["excursion"] for r in data]),
                        "delay": np.median(
                            [r["learned_delay_frames"] if lag == "cv" else lag for r in data]
                        )
                        / 10,
                    }
                )
    save("return_closure.csv", output)


def main(path, folder):
    data = load(path)
    rows = []
    for reference in ("angle", "speed"):
        d = Windows(*data, speed_reference=reference == "speed")
        single = np.ones(d.p.shape[1], int)
        for i in np.flatnonzero(d.good.any(1)):
            rows.extend(
                events(reference, d.ids[i], i + 1, d.p[i], d.b[i], d.r[i], 0.125, single, single)
            )
    for fly in range(1, 16):
        pos, phase, quality, _, block, cue = load_cue(folder / f"{fly:02}.npz", "vm")
        rows.extend(events("cue", fly, fly, pos, phase, quality, 0.5, block, cue))
    save("return_crossings.csv", rows)
    summarize(rows)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
