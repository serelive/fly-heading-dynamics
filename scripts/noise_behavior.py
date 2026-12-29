"""Paired behavior/EPG window features. Windows never cross trial boundaries."""

import sys
from pathlib import Path

import numpy as np
from noise_mechanisms import save
from scipy.io import loadmat


def wrap(x):
    return (x + 180) % 360 - 180


def load(path):
    data = loadmat(path, simplify_cells=True)["DarkData"]
    np.testing.assert_allclose(data["TwoP_Fs"], 10)
    ids = data["Fly"].ravel()

    def get(key):
        return data[key].astype(float)

    return (
        ids,
        get("FlyRotate_w2p"),
        get("FlyForward_w2p"),
        -np.rad2deg(np.unwrap(get("FlyPosition_w2p_aligned"))),
        -np.rad2deg(np.unwrap(get("BumpPosition"))),
        get("BumpR"),
    )


def features(data, n, lag=2, threshold=0.125, ref="heading", strict=False):
    ids, v, f, p, b, r = data
    t = np.arange(30, p.shape[1] - n - 6)

    def total(x, length=n + 1):
        acc = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
        return acc[:, t + length] - acc[:, t]

    net = p[:, t + n] - p[:, t]
    integral = 0.1 * (total(v) - 0.5 * (v[:, t] + v[:, t + n]))
    if ref == "speed":
        net = integral
    phase = b[:, t + n + lag] - b[:, t + lag]
    strength = np.minimum(r[:, t + lag], r[:, t + n + lag])
    good = strength > threshold
    if strict:
        good &= total(np.roll(r, -lag, axis=1) <= threshold) == 0
    if ref == "heading":
        good &= ~np.isin(ids, [377, 378])[:, None]
    # Require an extra 500 ms of immobility before onset to reduce residual calcium transients.
    still = total(np.roll((v != 0) | (f != 0), 5, axis=1), n + 6) == 0
    travel = 0.1 * (total(abs(v)) - 0.5 * (abs(v[:, t]) + abs(v[:, t + n])))
    energy = 0.1 * (total(v**2) - 0.5 * (v[:, t] ** 2 + v[:, t + n] ** 2))
    turn = travel > 3 * n
    back = turn & (abs(net) < 10)
    directed = turn & (abs(net) > 1.5 * n)
    slow = (abs(net) >= 1.2 * n) & (abs(net) <= 1.8 * n) & (travel < 2 * abs(net))
    return {
        "trial": np.broadcast_to(np.arange(len(ids))[:, None], net.shape),
        "time": np.broadcast_to(t, net.shape),
        "fly": np.broadcast_to(ids[:, None], net.shape),
        "angle": net,
        "phase": phase,
        "integral": integral,
        "travel": travel,
        "energy": energy,
        "strength": strength,
        "still": still,
        "back": back,
        "directed": directed,
        "turn": turn,
        "slow": slow,
        "good": good,
    }


def summarize(data):
    rows = []
    for n in [5, 10, 20, 50, 100, 300, 600]:
        for lag, threshold, ref, strict in [
            (2, 0.125, "heading", False),
            (0, 0.125, "heading", False),
            (2, 0.2, "heading", True),
            (2, 0.125, "speed", False),
        ]:
            if n != 20 and (lag != 2 or strict or ref == "speed"):
                continue
            d = features(data, n, lag, threshold, ref, strict)
            for fly in np.unique(d["fly"][d["good"]]):
                mask = (d["fly"] == fly) & d["good"]
                for group in ["good", "still", "back", "directed", "slow", "turn"]:
                    use = mask & d[group]
                    if not use.any():
                        continue
                    x = d["angle"][use]
                    y = d["phase"][use]
                    error = abs(wrap(y - x))
                    rows.append(
                        {
                            "fly": fly,
                            "seconds": n / 10,
                            "lag": lag,
                            "threshold": threshold,
                            "ref": ref,
                            "group": group,
                            "count": len(x),
                            "trials": len(np.unique(d["trial"][use])),
                            "mae": error.mean(),
                            "median_abs": np.median(error),
                            "signed_aligned": np.mean(wrap(y) * np.sign(x)),
                            "mean_turn": np.mean(abs(x)),
                            "mean_path": d["travel"][use].mean(),
                            "mean_disagreement": np.mean(abs(wrap(d["integral"][use] - x))),
                            "peak": d["strength"][use].mean(),
                        }
                    )
    save("behavior.csv", rows)


if __name__ == "__main__":
    summarize(load(Path(sys.argv[1])))
