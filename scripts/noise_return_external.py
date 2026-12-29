"""Independent records for the return-error analysis.

Run with the three input folders: extracted DANDI 000289, two-color PB
Dark trials (same as noise_external), and Turner-Evans Shi trials.
All sliding-window summaries are reduced to one value per fly and condition.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from noise_behavior import wrap
from noise_external import external
from noise_mechanisms import save
from noise_return import gain, mae, mean
from scipy.io import loadmat
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


def bump(signal, mode):
    """Estimate the first peak in the PB. Fit intercept and positive scale per frame."""
    count = signal.shape[1]
    positions = np.linspace(0, np.deg2rad(675), count)
    centered = signal - signal.mean(axis=1, keepdims=True)
    norm2 = (centered**2).sum(axis=1)
    if mode == "harmonic":
        design = np.column_stack((np.cos(positions), np.sin(positions), np.ones(count)))
        fit = signal @ np.linalg.pinv(design.T)
        z = fit[:, 0] + 1j * fit[:, 1]
        r2 = 1 - np.sum((signal - fit @ design.T) ** 2, axis=1) / norm2
        return -np.rad2deg(np.unwrap(np.angle(z))), r2, abs(z)
    if mode == "centers":
        positions = (np.arange(count) + 0.5) * np.deg2rad(675) / count
    # Profile out offset and amplitude. Search the remaining two parameters
    # (center, concentration) with local parabolic interpolation in center.
    kappa = np.geomspace(0.125, 32, 17)
    angles = np.deg2rad(np.arange(0, 360, 2))
    delta = np.cos(positions - angles[:, None]) - 1
    templates = np.exp(kappa[:, None, None] * delta)
    templates -= templates.mean(axis=2, keepdims=True)
    norms = np.linalg.norm(templates, axis=2)
    templates /= norms[:, :, None]
    estimates = []
    for block in np.array_split(centered, 12):
        projections = block @ templates.reshape(-1, count).T
        width, center = np.unravel_index(projections.argmax(1), norms.shape)
        values = projections.reshape(len(block), *norms.shape)[np.arange(len(block)), width]
        index = np.arange(len(block))
        best = values[index, center]
        prev = values[index, (center - 1) % len(angles)]
        nxt = values[index, (center + 1) % len(angles)]
        frac = 0.5 * (nxt - prev) / np.maximum(2 * best - prev - nxt, 1e-12)
        amp = best / norms[width, center] * (1 - np.exp(-2 * kappa[width]))
        estimates.append(np.column_stack((angles[center] + np.deg2rad(2) * frac, best**2, amp)))
    position, explained, amplitude = np.concatenate(estimates).T
    adjusted = 1 - (1 - explained / norm2) * (count - 1) / (count - 4)
    return -np.rad2deg(np.unwrap(position)), adjusted, amplitude


def load_cue(path, mode):
    with np.load(path) as d:
        clock = d["time"]
        assert (np.diff(clock) > 0).all() and np.isfinite(d["intensity"]).all()
        theta = np.unwrap(d["position"])
        phase, r2, amp = bump(d["intensity"], mode)
        tt = np.arange(0, clock[-1], 0.1)
        position, quality, amplitude = [
            np.interp(tt, clock, z) for z in (np.rad2deg(theta), r2, amp)
        ]
        # Interpolate real unit vectors on the circle for 100 ms readout times.
        z = np.exp(1j * np.deg2rad(phase))
        phase = np.rad2deg(np.unwrap(np.angle(np.interp(tt, clock, z))))
        block = np.zeros(len(tt), int)
        cue = np.zeros(len(tt), int)
        for num, (start, end, ct) in enumerate(zip(d["start"], d["end"], d["cue"], strict=True), 1):
            keep = (tt >= start + 3) & (tt < end - 3)
            block[keep] = num
            cue[keep] = int(ct)
        return position, phase, quality, amplitude, block, cue


def separated(t, mask, distance=20):
    """Select earliest eligible start, then the next beyond the final sample."""
    result = []
    last = -100000
    for loc in np.flatnonzero(mask):
        if t[loc] > last + distance:
            result.append(loc)
            last = t[loc]
    return np.asarray(result, dtype=int)


def match_cues(fly, name, features, err, dark, bright, t):
    rows = []
    left = np.flatnonzero(dark)
    right = np.flatnonzero(bright)
    if not len(left) or not len(right):
        return rows
    for tag, cols in features.items():
        design = np.column_stack(cols)
        pairs = cKDTree(design[left]).sparse_distance_matrix(
            cKDTree(design[right]), 1, p=np.inf, output_type="coo_matrix"
        )
        # No return interval is reused, including overlapping start times.
        blocked = np.zeros(t[-1] + 21, bool)
        chosen = []
        for j in np.argsort(pairs.data):
            a, b = left[pairs.row[j]], right[pairs.col[j]]
            if not blocked[t[a]] and not blocked[t[b]]:
                for at in (t[a], t[b]):
                    blocked[at - 20 : at + 21] = True
                chosen.append((a, b))
        if chosen:
            a, b = np.array(chosen).T
            rows.append(
                {
                    "fly": fly,
                    "test": name,
                    "match": tag,
                    "n": len(a),
                    "dark": mae(err[a]),
                    "bright": mae(err[b]),
                    "delta": mae(err[a]) - mae(err[b]),
                }
            )
    return rows


def cue_effect(fly, signals, name, lag=2, cut=0.5, net_limit=10, unit=False, by_block=False):
    p, b, q, amp, block, cue = signals
    t = np.arange(20, len(p) - 40 - lag)
    in_block = (block[t - 20] == block[t]) & (block[t + 40 + lag] == block[t]) & (block[t] != 0)
    idx = t[:, None] + np.arange(21)
    dx = np.diff(p[idx], axis=1)
    x = p[t + 20] - p[t]
    y = b[t + 20 + lag] - b[t + lag]
    travel = abs(dx).sum(1)
    score = np.minimum(q[t + lag], q[t + lag + 20])
    valid = in_block & (score > cut)
    back = valid & (abs(x) < net_limit) & (travel > 60)
    # Every cue-specific g uses all eligible two-second windows of that cue.
    g = np.ones(len(x))
    group = block[t] if by_block else cue[t]
    if not unit:
        for val in np.unique(group[valid]):
            use = valid & (group == val)
            g[use] = gain(x, y, use)
    err = wrap(y - g * x)
    outer = wrap(b[t + 40 + lag] - b[t - 20 + lag] - g * (p[t + 40] - p[t - 20]))
    quality = (q[t + 40 + lag] > cut) & (q[t - 20 + lag] > cut)
    magnitude = amp[idx + lag].min(1)
    rows = []
    for ct in (1, 2, 3):
        keep = back & (cue[t] == ct)
        other = valid & (cue[t] == ct)
        paired = keep & quality
        separated_ends = separated(t, keep)
        separated_extended = separated(t, paired, 60)
        rows.append(
            {
                "fly": fly,
                "test": name,
                "cue": ct,
                "starts": keep.sum(),
                "nonoverlap": len(separated_ends),
                "path": mean(travel[keep]),
                "net": mae(x[keep]),
                "gain": mean(g[other]),
                "mae": mae(err[keep]),
                "zero": mae(wrap(y[keep])),
                "disjoint": mae(err[separated_ends]),
                "n_outer": sum(paired),
                "agree": mean(err[paired] * outer[paired] > 0),
                "n_separate_outer": len(separated_extended),
                "agree_disjoint": mean(err[separated_extended] * outer[separated_extended] > 0),
                "all_mae": mae(err[other]),
                "all_agree": mean(err[other & quality] * outer[other & quality] > 0),
                "strength": mean(magnitude[keep]),
                "r2": mean(score[keep]),
                "rho": spearmanr(magnitude[keep], abs(err[keep])).statistic
                if keep.sum() >= 10
                else np.nan,
            }
        )
    matches = []
    if name == "vm":
        # Pair by kinematics, then additionally by neural precision proxies.
        speed = abs(dx).max(1) * 10
        ends = abs(dx[:, [0, -1]]).mean(1) * 10
        behavior = [x / 6, travel / 25, speed / 60, ends / 40]
        designs = {
            "motion": behavior,
            "quality": behavior + [score / 0.1, np.log(np.maximum(magnitude, 0.001)) / 0.4],
        }
        matches = match_cues(fly, name, designs, err, back & (cue[t] == 1), back & (cue[t] == 3), t)
        quiet = valid & (abs(x) < 10) & (travel < 10)
        for row in match_cues(
            fly, name, designs, err, quiet & (cue[t] == 1), quiet & (cue[t] == 3), t
        ):
            row["match"] = "quiet_" + row["match"]
            matches.append(row)
    return rows, matches


def visual(folder):
    results, matches = [], []
    for animal in range(1, 16):
        path = folder / f"{animal:02}.npz"
        obs = load_cue(path, "vm")
        for tag, changes in [
            ("vm", {}),
            ("lag0", {"lag": 0}),
            ("lag4", {"lag": 4}),
            ("near", {"net_limit": 5}),
            ("unit", {"unit": True}),
            ("block", {"by_block": True}),
            ("strict", {"cut": 0.65}),
            ("loose", {"cut": 0.25}),
        ]:
            rows, pairs = cue_effect(animal, obs, tag, **changes)
            results.extend(rows)
            matches.extend(pairs)
        for method, threshold in [("harmonic", 0.1), ("centers", 0.5)]:
            result, _ = cue_effect(animal, load_cue(path, method), method, cut=threshold)
            results.extend(result)
    save("return_visual.csv", results)
    save("return_visual_matches.csv", matches)


def two_color(folder):
    first = external(folder, "EPG", "both")
    other = external(folder, "D7", "both")
    np.testing.assert_allclose(first[:, 0], other[:, 0])
    rows = []
    # Constants in the relative phases (the peaks are nearly 180 degrees apart)
    # cancel in each channel's angular displacement. Both PB channels have the same sign.
    for lag, cut, net_limit, fit in [
        (1, 0, 10, True),
        (0, 0, 10, True),
        (2, 0, 10, True),
        (1, 0, 3, True),
        (1, 0.075, 10, True),
        (1, 0, 10, False),
    ]:
        for animal in range(10):
            sl = slice(5 * animal, 5 * animal + 5)
            p = first[sl, 0]
            t = np.arange(p.shape[1] - 14)
            n = 12
            x = p[:, t + n] - p[:, t]
            w = abs(np.diff(p[:, t[:, None] + np.arange(n + 1)], axis=-1)).sum(-1)
            ok = np.ones_like(x, bool)
            errors = []
            for record in (first, other):
                a = -record[sl, 1]
                q = record[sl, 2]
                y = a[:, t + lag + n] - a[:, t + lag]
                good = (q[:, t + lag] > cut) & (q[:, t + lag + n] > cut)
                ok &= good
                prediction = gain(x, y, good)[:, None] * x if fit else 0
                errors.append(wrap(y - prediction))
            u, v = errors
            for group, test in [("back", w > 60), ("quiet", w < 10)]:
                keep = ok & (abs(x) < net_limit) & test
                # Decouple trial-wide preferences from synchronous errors by a 30 s shift.
                m = np.where(t + 180 < len(t), t + 180, t - 180)
                sync = keep & ok[:, m]
                disjoint = np.zeros_like(keep)
                for k in range(len(keep)):
                    disjoint[k, separated(t, keep[k], n)] = True
                rows.append(
                    {
                        "fly": animal + 1,
                        "green": "EPG" if animal < 5 else "D7",
                        "lag": lag,
                        "cut": cut,
                        "net_limit": net_limit,
                        "fit": int(fit),
                        "group": group,
                        "starts": keep.sum(),
                        "epg": mae(u[keep]),
                        "d7": mae(v[keep]),
                        "same": mean(u[keep] * v[keep] > 0),
                        "n_disjoint": disjoint.sum(),
                        "disjoint": mean(u[disjoint] * v[disjoint] > 0),
                        "actual": mean(u[sync] * v[sync] > 0),
                        "placebo": mean(u[sync] * v[:, m][sync] > 0),
                        "product": mean(np.sin(np.deg2rad(u[keep])) * np.sin(np.deg2rad(v[keep]))),
                    }
                )
    save("return_two_color.csv", rows)


def shi_record(path):
    """EB imaging in the 2020 perturbation study. Follow SortVis and PositionConverter."""
    _, group, date, description = path.name.split("__")
    animal = date + description.split("_")[0]
    temperature = int("_30C_" in description)
    trial = int(path.stem.rsplit("_", 1)[1])
    mat = loadmat(path, simplify_cells=True)
    raw = mat["positionDat"]
    signal = mat["ROIaveMax"]
    planes = round(len(raw["tFrameGrab"]) / signal.shape[1])
    clock = raw["t"] - raw["t"][0]
    frames = (raw["tFrameGrab"][::planes].astype(float) - float(raw["tVR"][0])) / 10000
    assert signal.shape == (16, len(frames))
    assert (np.diff(frames) > 0).all() and (np.diff(clock) > 0).all()
    c1, c2 = (1.83, 1.31) if int(date) > 20190820 else (1.18, 0.903)
    pos = 0.5 * (
        c1 * (raw["dx0"] * np.cos(np.pi / 6) + raw["dy0"] * 0.5)
        + c2 * (raw["dx1"] * np.cos(np.pi / 6) - raw["dy1"] * 0.5)
    )
    time = np.arange(6, min(frames[-1], clock[-1]) - 1, 0.1)
    i = np.searchsorted(clock, time)
    direction = raw["direction"][i]
    first = time[np.flatnonzero(direction != 0)[0]]
    last = time[np.flatnonzero(direction != 0)[-1]]
    dark = (direction == 0) & (time < first - 2)
    cl = (direction > 0) & (time > first + 30) & (time < last - 2) & (raw["olgain"][i] == 0)
    jumps = np.flatnonzero(np.diff(raw["trans"][i]) != 0)
    if len(jumps):
        cl &= time < time[jumps[0]] - 2
    behavior = np.interp(time, clock, pos)
    weights = np.exp(2j * np.pi * np.arange(16) / 16)
    # Same 11-frame, third-order filter and minimum subtraction as ShiD7Analysis.
    readouts = []
    for image in [savgol_filter(signal, 11, 3, axis=1), signal]:
        z = weights @ image
        strength = abs(z) / (image - image.min()).sum(0)
        phase = np.rad2deg(np.unwrap(np.angle(z)))
        readouts.append((np.interp(time, frames, phase), np.interp(time, frames, strength)))
    return group, animal, temperature, trial, behavior, dark, cl, readouts


def perturbation(folder):
    rows = []
    configs = [
        ("main", 2, 0.075, 10, 0),
        ("no_cut", 2, 0, 10, 0),
        ("high", 2, 0.125, 10, 0),
        ("near", 2, 0.075, 5, 0),
        ("no_sg", 2, 0.075, 10, 1),
        ("lag0", 0, 0.075, 10, 0),
        ("lag4", 4, 0.075, 10, 0),
    ]
    bag = defaultdict(list)
    files = sorted(folder.glob("Shi__*[0-9].mat"))
    if len(files) != 188:
        raise ValueError(f"Expected 188 trial files in {folder}, found {len(files)}")
    for path in files:
        group, animal, temp, trial, p, dark, cl, readouts = shi_record(path)
        if temp and trial == 1:  # Authors' window analysis compares trials 1,2 to hot trials 2,3.
            continue
        for cue, mask in [("dark", dark), ("stripe", cl)]:
            for label, lag, cut, limit, method in configs:
                phase, r = readouts[method]
                t = np.flatnonzero(mask[: -20 - lag] & mask[20 + lag :])
                idx = t[:, None] + np.arange(21)
                x = p[t + 20] - p[t]
                travel = abs(np.diff(p[idx], axis=1)).sum(1)
                y = phase[t + 20 + lag] - phase[t + lag]
                quality = np.minimum(r[t + lag], r[t + 20 + lag])
                good = quality > cut
                g = gain(x, y, good)
                err = wrap(y - g * x)
                back = good & (abs(x) < limit) & (travel > 60)
                quiet = good & (abs(x) < limit) & (travel < 10)
                sep = np.zeros_like(back)
                sep[separated(t, back)] = True
                strong = back & (r[idx + lag].min(1) > 0.125)
                bag[group, animal, temp, cue, label].append(
                    np.column_stack(
                        [x, travel, err, wrap(y), quality, good, back, quiet, sep, strong]
                    )
                )
    for (group, animal, temp, cue, label), trials in bag.items():
        x, travel, err, raw, quality, *flags = np.concatenate(trials).T
        good, back, quiet, disjoint, strong = [col.astype(bool) for col in flags]
        rows.append(
            {
                "group": group,
                "fly": animal,
                "hot": temp,
                "cue": cue,
                "test": label,
                "trials": len(trials),
                "starts": sum(back),
                "nonoverlap": sum(disjoint),
                "mae": mae(err[back]),
                "disjoint": mae(err[disjoint]),
                "net": mae(x[back]),
                "travel": mean(travel[back]),
                "zero": mae(raw[back]),
                "unit": mae(wrap(raw[back] - x[back])),
                "quiet": mae(err[quiet]),
                "all_mae": mae(err[good]),
                "strength": mean(quality[back]),
                "valid": mean(good),
                "strong_n": sum(strong),
                "strong_mae": mae(err[strong]),
                "jump60": mean(abs(err[back]) > 60),
            }
        )
    save("return_perturb.csv", rows)


def validate_example(folder):
    """Check a public author fit against the precise NWB data matrix it used."""
    ref = loadmat(folder.parent / "epg_basnak_author1.mat", simplify_cells=True)["continuous_data"]
    with np.load(folder / "04.npz") as sample:
        np.testing.assert_array_equal(sample["intensity"], ref["dff_matrix"])
        np.testing.assert_allclose(sample["position"], ref["heading"])
        time = sample["time"]
        np.testing.assert_allclose(time, ref["time"])
        position, quality, _ = bump(sample["intensity"], "vm")
    author = -np.rad2deg(np.unwrap(ref["bump_pos"]))
    good = (quality > 0.5) & (ref["adj_rs"] > 0.5)
    agreement = mean((quality > 0.5) == (ref["adj_rs"] > 0.5))
    rows = []
    for seconds in [1, 2, 4]:
        start = np.flatnonzero(time + seconds < time[-1])
        stop = np.searchsorted(time, time[start] + seconds)
        keep = good[start] & good[stop]
        e = wrap(position[stop] - position[start] - author[stop] + author[start])[keep]
        rows.append(
            {
                "subject": 4,
                "seconds": seconds,
                "frames": len(time),
                "threshold_agreement": agreement,
                "n": sum(keep),
                "mae": mae(e),
                "median": np.median(abs(e)),
                "p95": np.quantile(abs(e), 0.95),
            }
        )
    save("return_author_check.csv", rows)


if __name__ == "__main__":
    validate_example(Path(sys.argv[1]))
    visual(Path(sys.argv[1]))
    two_color(Path(sys.argv[2]))
    perturbation(Path(sys.argv[3]))
