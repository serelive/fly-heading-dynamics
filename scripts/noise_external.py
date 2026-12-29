"""Independent PB data from Turner-Evans 2020. Reserve first trial for alignment, include it in fold training."""

import sys
from pathlib import Path

import numpy as np
from noise_behavior import wrap
from noise_mechanisms import save
from scipy.io import loadmat
from scipy.signal import csd, savgol_filter, welch


def external(folder, channel, side):
    records = []
    names = (folder / "files.txt").read_text().splitlines()
    assert len(names) == 50
    for i in range(0, 50, 5):
        assert len({f.rsplit("_", 1)[0] for f in names[i : i + 5]}) == 1
    for index, name in enumerate(names):
        mat = loadmat(folder / f"{index:02}.mat", simplify_cells=True)
        color = "G" if "GreenEPGs" in name else "R"
        if channel == "D7":
            color = "R" if color == "G" else "G"
        intensity = mat[color + "ROIaveMax"][1:17].reshape(2, 8, -1)
        raw = mat["positionDat"]
        # MatchData and PositionConverter in the authors' Imaging/utils, pre-2019 ball.
        planes = round(len(raw["tFrameGrab"]) / intensity.shape[-1])
        stamp = (raw["tFrameGrab"][::planes].astype(float) - float(raw["tVR"][0])) / 10000
        clock = raw["t"] - raw["t"][0]
        rotation = 0.57 * (
            np.cos(np.pi / 6) * (raw["dx0"].astype(float) + raw["dx1"])
            + 0.5 * (raw["dy0"].astype(float) - raw["dy1"])
        )
        assert len(stamp) == intensity.shape[-1] and (np.diff(stamp) > 0).all()
        # Keep a common 108 s interval away from the edges.
        times = 3 + np.arange(108 * 6) / 6
        assert stamp[0] < times[0] and stamp[-1] > times[-1] and clock[-1] > times[-1]
        signal = intensity.mean(axis=0) if side == "both" else intensity[side]
        if channel == "EPGsmoothed":
            signal = savgol_filter(signal, 11, 3, axis=1)
        z = np.exp(2j * np.pi * np.arange(8) / 8) @ signal
        strength = abs(z) / (signal - signal.min()).sum(axis=0)
        records.append(
            [
                np.interp(times, clock, rotation),
                np.interp(times, stamp, np.rad2deg(np.unwrap(np.angle(z)))),
                np.interp(times, stamp, strength),
            ]
        )
    return np.asarray(records)


def audit(records, label, lag, threshold):
    result = []
    for animal, trials in enumerate(np.split(records, 10)):
        angle, phase, strength = trials.transpose(1, 0, 2)
        # Gain and direction convention based on first trial or other training trials.
        x = np.diff(angle, axis=1)
        y = np.diff(phase, axis=1)
        stop = x.shape[1] - lag
        corr = np.corrcoef(x[0, :stop], y[0, lag:])[0, 1]
        phase = -phase  # Common PB sign from first-trial correlations.
        coh = []
        valid_blocks = []
        for trial in range(1, 5):
            for start in range(0, stop - 72 + 1, 72):
                if strength[trial, start : start + 73].min() > threshold:
                    valid_blocks.append((trial, start))
        if len(valid_blocks) >= 5:
            ii, jj = map(np.asarray, zip(*valid_blocks, strict=True))
            index = jj[:, None] + np.arange(72)
            xx = x[ii[:, None], index]
            yy = y[ii[:, None], index]
            f, px = welch(xx, fs=6, nperseg=72)
            _, py = welch(yy, fs=6, nperseg=72)
            _, xy = csd(xx, yy, fs=6, nperseg=72)
            values = abs(xy.mean(axis=0)) ** 2 / (px.mean(axis=0) * py.mean(axis=0))
            coh = [values[(f > lo) & (f <= hi)].mean() for lo, hi in [(0, 0.25), (1, 2)]]
        else:
            coh = [np.nan] * 2
        for seconds in (1, 2):
            n = 6 * seconds
            t = np.arange(0, angle.shape[1] - n - 4, n)
            net = angle[:, t + n] - angle[:, t]
            travel = abs(x[:, t[:, None] + np.arange(n)]).sum(axis=2)
            shift = phase[:, t + n + lag] - phase[:, t + lag]
            valid = np.minimum(strength[:, t + lag], strength[:, t + n + lag]) > threshold
            fitted = np.zeros_like(net)
            gains = []
            for test in range(1, 5):
                train = valid.copy()
                train[test] = False
                gain = net[train] @ shift[train] / (net[train] @ net[train])
                gains.append(gain)
                fitted[test] = gain * net[test]
            valid[0] = False
            row = {
                "set": label,
                "fly": animal,
                "lag": lag,
                "cut": threshold,
                "seconds": seconds,
                "corr0": corr,
                "gain": np.median(gains),
                "blocks": len(valid_blocks),
                "low": coh[0],
                "high": coh[1],
            }
            for group, use in [
                ("turn", (abs(net) > 30) & (travel > 30 * seconds)),
                ("back", (abs(net) < 10) & (travel > 30 * seconds)),
                ("quiet", (abs(net) < 10) & (travel < 10)),
            ]:
                mask = valid & use
                row[group + "_n"] = mask.sum()
                row[group + "_constant"] = abs(wrap(shift[mask])).mean() if mask.any() else np.nan
                for tag, pred in [("raw", net), ("gain", fitted)]:
                    diff = abs(wrap(shift[mask] - pred[mask]))
                    row[group + "_" + tag] = diff.mean() if len(diff) else np.nan
            result.append(row)
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = []
    for channel, side in [
        ("EPG", "both"),
        ("EPG", 0),
        ("EPG", 1),
        ("D7", "both"),
        ("EPGsmoothed", "both"),
    ]:
        dataset = external(folder, channel, side)
        for lag, threshold in [(1, 0), (0, 0), (2, 0), (1, 0.075)]:
            rows.extend(audit(dataset, channel + str(side), lag, threshold))
    save("independent.csv", rows)
