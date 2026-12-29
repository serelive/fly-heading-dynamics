"""Compare readouts on the same exact-return events. Pass Noorman2024.mat.

Add --nested after noise_return_persistence.py to repeat the persistence test
with these readouts and with interlaced sets of imaging regions.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from noise_behavior import wrap
from noise_paths import ROOT, input_path, output_path
from noise_summary import column
from scipy.io import loadmat

STUDY = Path(__file__).resolve().parents[1] / ROOT


def read_events(name):
    with input_path(name, root=STUDY).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def normalize(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.linalg.norm(centered, axis=-1, keepdims=True)


def peak(scores):
    """Parabolic refinement of a circular maximum."""
    k = scores.argmax(axis=1)
    rows = np.arange(len(k))
    left = scores[rows, k - 1]
    right = scores[rows, (k + 1) % scores.shape[1]]
    return k + 0.5 * (right - left) / (2 * scores[rows, k] - left - right)


def fit_center(x, centers):
    # Optimize baseline and amplitude by normalized correlation for each width.
    angles = np.deg2rad(np.arange(360))
    cosine = np.cos(centers[:, None] - angles)
    best = np.full(len(x), -np.inf)
    phase = np.zeros(len(x))
    for concentration in np.geomspace(0.05, 32, 24):
        templates = normalize(np.exp(concentration * cosine.T))
        scores = x @ templates.T
        quality = scores.max(axis=1)
        improve = quality > best
        phase[improve] = -peak(scores[improve])
        best[improve] = quality[improve]
    return phase, best


def decode_pair(data, record, start, end):
    stop = end + 2
    j = np.floor(stop).astype(int)
    fraction = stop - j
    frames = np.stack([start + 2, j, j + 1], axis=1)
    centers = data["WedgeCenters"].ravel()
    raw = data["ROI_Data_Dfof"][:, frames, record[:, None]].transpose(1, 2, 0)
    x = normalize(raw)

    def interpolate(delta):
        return wrap(delta[:, 0] + fraction * wrap(delta[:, 1] - delta[:, 0]))

    def displacement(phase):
        phase = phase.reshape(-1, 3)
        return interpolate(phase[:, 1:] - phase[:, :1])

    vectors = np.exp(1j * centers)
    pva = displacement(-np.angle(raw @ vectors, deg=True))
    fit, quality = fit_center(x.reshape(-1, len(centers)), centers)
    spectrum = np.fft.rfft(x, axis=-1)
    cross = spectrum[:, :1].conj() * spectrum[:, 1:]
    correlation = np.fft.irfft(cross, axis=-1)
    shifts = -peak(correlation.reshape(-1, len(centers))) * 360 / len(centers)
    bin_width = 360 / len(centers)
    np.testing.assert_allclose(np.diff(np.rad2deg(centers)), bin_width, atol=1e-8)
    methods = {
        "PVA": pva,
        "von_Mises": displacement(fit),
        "profile": interpolate(shifts.reshape(-1, 2)),
        "max_ROI": displacement(-bin_width * raw.argmax(axis=-1)),
        "max_refined": displacement(-bin_width * peak(raw.reshape(-1, len(centers)))),
    }
    halves = [displacement(-np.angle(raw[:, :, k::2] @ vectors[k::2], deg=True)) for k in (0, 1)]
    return methods, halves, quality.reshape(-1, 3).min(axis=1)


def nested_readout(data):
    events = read_events("return_nested_events.csv")
    record = column(events, "record").astype(int) - 1
    fly = column(events, "fly").astype(int)

    def pair(prefix, reference):
        start = column(events, prefix + "start").astype(int)
        end = column(events, prefix + "end")
        methods, halves, _ = decode_pair(data, record, start, end)
        np.testing.assert_allclose(wrap(methods["PVA"] - column(events, reference)), 0, atol=1e-6)
        return methods, halves

    inside, first = pair("", "inner")
    outside, second = pair("outer_", "outer")
    comparisons = {method: (inside[method], outside[method]) for method in inside}
    comparisons["odd_then_even"] = first[0], second[1]
    comparisons["even_then_odd"] = first[1], second[0]
    rows = []
    for method, (inner, outer) in comparisons.items():
        for animal in np.unique(fly):
            m = fly == animal
            base = abs(outer[m]).mean()
            predicted = abs(wrap(outer[m] - inner[m])).mean()
            rows.append(
                {
                    "method": method,
                    "fly": animal,
                    "events": m.sum(),
                    "inner_mae": abs(inner[m]).mean(),
                    "outer_mae": base,
                    "using_inner_mae": predicted,
                    "improvement": base - predicted,
                    "same": (inner[m] * outer[m] > 0).mean(),
                }
            )
    with output_path("return_nested_readout.csv", root=STUDY).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(path, nested=False):
    data = loadmat(path, simplify_cells=True)["DarkData"]
    events = [
        r
        for r in read_events("return_crossings.csv")
        if r["dataset"] == "angle" and r["e2"] and np.isfinite(float(r["e2"]))
    ]
    fly = column(events, "fly").astype(int)
    record = column(events, "record").astype(int) - 1
    start = column(events, "frame").astype(int)
    methods, _, quality = decode_pair(data, record, start, column(events, "crossing_frame"))
    pva = methods["PVA"]
    np.testing.assert_allclose(wrap(pva - column(events, "e2")), 0, atol=1e-6)
    groups = {
        "all": np.ones(len(events), bool),
        "strong": column(events, "min_quality") > 0.2,
        "fit_r2_over_0.8": quality > np.sqrt(0.8),
    }
    with output_path("return_readout.csv", root=STUDY).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "group",
                "method",
                "fly",
                "events",
                "mae_deg",
                "mean_abs_difference_from_pva_deg",
                "sign_agreement",
            ]
        )
        for group, selected in groups.items():
            for name, values in methods.items():
                stats = []
                for animal in np.unique(fly):
                    mask = selected & (fly == animal)
                    a, b = values[mask], pva[mask]
                    stats.append([abs(a).mean(), abs(wrap(a - b)).mean(), (a * b > 0).mean()])
                    writer.writerow([group, name, animal, mask.sum(), *stats[-1]])
                median = np.median(stats, axis=0)
                writer.writerow([group, name, "median", selected.sum(), *median])
                print(group, name, selected.sum(), median)
    if nested:
        nested_readout(data)


if __name__ == "__main__":
    main(sys.argv[1], "--nested" in sys.argv)
