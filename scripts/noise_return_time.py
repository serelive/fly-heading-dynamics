"""Scaling of return errors with window length in two independent datasets.

Use all available starts every 0.1 s to estimate time averages. Only animal
summaries enter comparisons; overlapping windows are never treated as replicates.
"""

import sys
from pathlib import Path

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save
from noise_return import Windows, balanced_split, gain, mae, mean
from noise_return_external import load_cue, separated
from scipy.ndimage import minimum_filter1d
from scipy.signal import lfilter, savgol_filter

DURATIONS = (10, 20, 40, 80)


def summarize(err):
    if not len(err):
        return {
            "mae": np.nan,
            "median": np.nan,
            "rms": np.nan,
            "drift": np.nan,
            "dispersion": np.nan,
        }
    z = np.mean(np.exp(1j * np.deg2rad(err)))
    return {
        "mae": mae(err),
        "median": np.median(abs(err)),
        "rms": np.sqrt(mean(err**2)),
        "drift": np.angle(z, deg=True),
        "dispersion": -np.log(abs(z)),
    }


def forecast(fly, totals):
    """Use the *other* four records for the 2 s scale. Gains stay trial-specific.

    Compare predicted mean absolute errors to the empirical test-trial means.
    Within a duration, average deviations weighting trials by eligible time.
    Also score the predicted mean unit vector on single held-out windows.
    """
    n, absolute, cosine = totals.transpose(1, 0, 2)
    n2 = n[1].sum() - n[1]
    assert (n2 > 0).all()
    scale = (absolute[1].sum() - absolute[1]) / n2
    concentration = np.clip((cosine[1].sum() - cosine[1]) / n2, 0, 1)
    ratios = np.array(DURATIONS)[:, None] / 20
    held = np.array([0, 2, 3])
    rows = []
    for family, exponent in [("flat", 0), ("sqrt", 0.5), ("linear", 1)]:
        expected = scale * ratios**exponent
        # For a zero-mean wrapped Gaussian the first moment is exp(-variance/2).
        moment = concentration ** (ratios ** (2 * exponent))
        gap = np.abs(absolute - expected * n).sum(1) / n.sum(1)
        score = ((1 + moment**2) * n - 2 * moment * cosine).sum(1) / n.sum(1)
        rows.append(
            {
                "fly": fly,
                "family": family,
                "delta": gap[held].mean(),
                "score": score[held].mean(),
                "delta1": gap[0],
                "delta4": gap[2],
                "delta8": gap[3],
            }
        )
    return rows


def main_curves(data):
    rows, validation = [], []
    for lag, reference in [(2, "angle"), (0, "angle"), (4, "angle"), (2, "speed")]:
        d = Windows(*data, lag=lag, speed_reference=reference == "speed")
        acc = np.cumsum(abs(d.v), axis=1)
        totals = []
        for frames in DURATIONS:
            starts = np.arange(30, d.p.shape[1] - frames - 6)
            stops = starts + frames
            sec = frames / 10
            x = d.p[:, stops] - d.p[:, starts]
            y = d.b[:, stops + lag] - d.b[:, starts + lag]
            e = wrap(y - d.g[:, None] * x)
            q = np.minimum(d.r[:, stops + lag], d.r[:, starts + lag])
            s = (
                acc[:, stops] - acc[:, starts] + 0.5 * (abs(d.v[:, starts]) - abs(d.v[:, stops]))
            ) * 0.1
            near = abs(x) < 10
            back = near & (q > 0.125) & (s > 30 * sec)
            standard = lag == 2 and reference == "angle"
            tests = {"back": back}
            if standard:
                totals.append(
                    np.stack(
                        [back.sum(1), (abs(e) * back).sum(1), (np.cos(np.deg2rad(e)) * back).sum(1)]
                    )
                )
                minimum = minimum_filter1d(d.r, frames + 1, axis=1)[:, starts + lag + frames // 2]
                tests.update(
                    {
                        "quiet": near & (s < 10) & (q > 0.125),
                        "slow": near & (s < 5 * sec) & (q > 0.125),
                        "speed30_60": back & (s < 60 * sec),
                        "path60_120": near & (s > 60) & (s < 120) & (q > 0.125),
                        "near5": back & (abs(x) < 5),
                        "strong": back & (minimum > 0.2),
                        "no_cut": near & (s > 30 * sec),
                    }
                )
            for animal in d.animals:
                for test, criteria in tests.items():
                    i, j = np.where(criteria & (d.ids == animal)[:, None])
                    err = e[i, j]
                    separate = np.concatenate(
                        [
                            e[record, separated(starts, criteria[record], frames)]
                            for record in np.flatnonzero(d.ids == animal)
                        ]
                    )
                    rows.append(
                        dict(
                            fly=animal,
                            source=reference,
                            lag=lag,
                            seconds=sec,
                            test=test,
                            starts=len(i),
                            nonoverlap=len(separate),
                            disjoint=mae(separate),
                            speed=mean(s[i, j]) / sec,
                            endpoint_R=mean(q[i, j]),
                            **summarize(err),
                        )
                    )
                    if not standard or test != "back":
                        continue
                    # Pre-event strength, separated from the first calcium sample by >=1.1 s.
                    before = d.r[i[:, None], starts[j, None] + lag + np.arange(-20, -10)].mean(1)
                    for name, level in [("prior", before), ("ends", q[i, j])]:
                        low, high = balanced_split(i, level)
                        for tag, use in [("low", low), ("high", high)]:
                            rows.append(
                                dict(
                                    fly=animal,
                                    source=reference,
                                    lag=lag,
                                    seconds=sec,
                                    test=name + "_" + tag,
                                    starts=sum(use),
                                    nonoverlap=np.nan,
                                    disjoint=np.nan,
                                    speed=mean(s[i, j][use]) / sec,
                                    endpoint_R=mean(q[i, j][use]),
                                    **summarize(err[use]),
                                )
                            )
        if lag == 2 and reference == "angle":
            for animal in d.animals:
                validation.extend(forecast(animal, np.array(totals)[:, :, d.ids == animal]))
    save("return_time.csv", rows)
    save("return_forecast.csv", validation)


def cue_curves(folder):
    rows = []
    for animal in range(1, 16):
        path = folder / f"{animal:02}.npz"
        for mode in ["vm", "harmonic"]:
            p, b, q, _, block, cue = load_cue(path, mode)
            travel = np.cumsum(abs(np.diff(p, prepend=p[0])))
            options = (
                [("harmonic", 2, 0.1)]
                if mode == "harmonic"
                else [
                    ("vm", 2, 0.5),
                    ("unit", 2, 0.5),
                    ("lag0", 0, 0.5),
                    ("lag4", 4, 0.5),
                    ("strict", 2, 0.65),
                ]
            )
            for tag, lag, cut in options:
                for condition in (1, 2, 3):
                    # Reuse the condition-specific 2 s calibration at every duration.
                    t = np.arange(20, len(p) - 40 - lag)
                    use = (
                        (block[t - 20] == block[t + 40 + lag])
                        & (cue[t] == condition)
                        & (q[t + lag] > cut)
                        & (q[t + 20 + lag] > cut)
                    )
                    g = (
                        1.0
                        if tag == "unit"
                        else gain(p[t + 20] - p[t], b[t + 20 + lag] - b[t + lag], use)
                    )
                    for n in DURATIONS:
                        sec = n / 10
                        start = np.arange(0, len(p) - n - lag)
                        end = start + n
                        valid = (cue[start] == condition) & (block[start] == block[end + lag])
                        valid &= (q[start + lag] > cut) & (q[end + lag] > cut)
                        x = p[end] - p[start]
                        s = travel[end] - travel[start]
                        err = wrap(b[end + lag] - b[start + lag] - g * x)
                        back = valid & (abs(x) < 10) & (s > 30 * sec)
                        for label, mask in [
                            ("back", back),
                            ("speed30_60", back & (s < 60 * sec)),
                            ("slow", valid & (abs(x) < 10) & (s < 5 * sec)),
                            ("slow10", valid & (abs(x) < 10) & (s < 10 * sec)),
                            ("all", valid),
                        ]:
                            independent = separated(start, mask, n)
                            rows.append(
                                dict(
                                    fly=animal,
                                    cue=condition,
                                    method=tag,
                                    test=label,
                                    seconds=sec,
                                    starts=sum(mask),
                                    nonoverlap=len(independent),
                                    speed=mean(s[mask]) / sec,
                                    disjoint=mae(err[independent]),
                                    **summarize(err[mask]),
                                )
                            )
    save("return_cue_time.csv", rows)


def delay_check(data):
    """Ideal gain on the actual ball trace, then temporal filtering of the population vector.

    These time constants are a sensitivity grid, not estimates of the calcium kinetics.
    """
    d = Windows(*data)
    true_vector = np.exp(1j * np.deg2rad(d.g[:, None] * d.p))
    i, j = np.where(d.back)
    start = d.t[j]
    agree, orig = [], d.err[i, j]
    for tau in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
        decay = np.exp(-0.1 / tau)
        z = lfilter([1 - decay], [1, -decay], true_vector, axis=1)
        smooth = savgol_filter(z.real, 11, 3, axis=1) + 1j * savgol_filter(z.imag, 11, 3, axis=1)
        angle = np.rad2deg(np.unwrap(np.angle(smooth)))
        residual = wrap(angle[i, start + 22] - angle[i, start + 2] - d.g[i] * d.x[i, j])
        far = start + 42
        use = far < angle.shape[1]
        outer = wrap(
            angle[i, far.clip(max=angle.shape[1] - 1)]
            - angle[i, start - 18]
            - d.g[i] * (d.p[i, (far - 2).clip(max=d.p.shape[1] - 1)] - d.p[i, start - 20])
        )
        for animal in d.animals:
            keep = d.ids[i] == animal
            agree.append(
                {
                    "fly": animal,
                    "tau": tau,
                    "simulated": mae(residual[keep]),
                    "original": mae(orig[keep]),
                    "after": mae(wrap(orig[keep] - residual[keep])),
                    "same": mean(orig[keep] * residual[keep] > 0),
                    "outer": mean(residual[keep & use] * outer[keep & use] > 0),
                }
            )
    save("return_filter_control.csv", agree)


if __name__ == "__main__":
    data = load(sys.argv[1])
    main_curves(data)
    delay_check(data)
    cue_curves(Path(sys.argv[2]))
