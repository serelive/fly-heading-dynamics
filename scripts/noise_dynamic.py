"""Synchronous dynamic readout for the course talk. Run after noise_return_closure.py.

python scripts/noise_dynamic.py CACHE/Noorman2024.mat CACHE/epg_basnak
"""

import sys
from pathlib import Path

import numpy as np
from noise_behavior import load, wrap
from noise_delay import observed, stops
from noise_mechanisms import save
from noise_return import Windows, gain, mae
from noise_return_external import load_cue, match_cues, separated
from noise_return_memory import Returns
from noise_return_persistence import assess, comparisons, disjoint, outer_times, pair_quality
from noise_simple_return import response
from noise_speed_decay import simulate
from noise_summary import column, select


def phase(angle, g):
    return observed(np.exp(1j * np.deg2rad(angle * g)), 0)


def stop_curves(d):
    i, t = stops(d, 5)
    sign = np.sign(d.p[i, t] - d.p[i, t - 5])[:, None]
    angle = response(d.p, 0.2)
    g = gain(angle[:, d.t + 20] - angle[:, d.t], d.y, d.good & (abs(d.x) >= 10))
    scales = np.array([np.median(g[(d.ids == d.ids[j]) & (np.arange(len(g)) != j)]) for j in i])
    pos = d.p[i[:, None], t[:, None] + np.minimum(np.arange(-30, 17), 0)]
    pos = (pos - pos[:, :1]) * scales[:, None]
    clock = t[:, None] + np.arange(11)
    predictions = {
        "measured": d.b[i[:, None], clock],
        "fixed": pos[:, 28:39],
        "fixed_smooth": phase(pos, 1)[:, 28:39],
        "simple": phase(response(pos, 0.2), 1)[:, 30:41],
        "network": observed(simulate(pos, 0.15), 0)[:, 30:41],
        "calcium": observed(simulate(pos, 0), 0.2)[:, 30:41],
    }
    rows = []
    for name, y in predictions.items():
        delta = wrap(y - y[:, :1]) * sign
        for k in range(11):
            for animal in d.animals:
                m = (d.ids[i] == animal) & (d.r[i, t + k] > 0.125)
                rows.append(
                    {
                        "fly": animal,
                        "model": name,
                        "seconds": k / 10,
                        "n": m.sum(),
                        "positive": (delta[m, k] > 0).sum(),
                        "mean": delta[m, k].mean(),
                    }
                )
    save("return_observation_dynamic_stops.csv", rows)


def calibration_blocks(d):
    for fold in range(5):
        outside = (d.t + 20 < 2400 * fold - 200) | (d.t >= 2400 * (fold + 1) + 200)
        span = slice(fold * 2400, (fold + 1) * 2400)
        yield span, d.good & outside & (abs(d.x) >= 10)


def block_predictions(d):
    angle = response(d.p, 0.2)
    pred = np.zeros_like(d.p)
    scales = []
    for span, train in calibration_blocks(d):
        scale = gain(angle[:, d.t + 20] - angle[:, d.t], d.y, train)
        pred[:, span] = phase(angle, scale[:, None])[:, span]
        scales.append(scale)
    return pred, np.array(scales)


def curves(d, pred):
    unit = phase(response(d.p, 0.2), 1)
    static_gain = np.zeros_like(d.p)
    for span, train in calibration_blocks(d):
        static_gain[:, span] = gain(d.x, d.y, train)[:, None]
    acc = np.cumsum(abs(d.v), axis=1)
    rows = []
    # At 10 Hz, five frames between window lengths give a 0.5 s grid.
    for n in range(10, 81, 5):
        start = np.arange(30, d.p.shape[1] - n - 6)
        start = start[start // 2400 == (start + n + 5) // 2400]
        end = start + n
        net = d.p[:, end] - d.p[:, start]
        travel = (acc[:, end] - acc[:, start] + 0.5 * (abs(d.v[:, start]) - abs(d.v[:, end]))) * 0.1
        valid = (d.r[:, start] > 0.125) & (d.r[:, end] > 0.125)
        y = d.b[:, end] - d.b[:, start]
        static_error = wrap(y - static_gain[:, start] * net)
        fixed = wrap(y - (unit[:, end] - unit[:, start]))
        err = wrap(y - (pred[:, end] - pred[:, start]))
        for name, group in [
            ("back", (abs(net) < 10) & (travel > 3 * n)),
            ("slow", (abs(net) < 10) & (travel < 0.5 * n)),
            ("turn", (abs(net) > 30) & (travel > 3 * n)),
        ]:
            if name == "turn" and n != 20:
                continue
            use = valid & group
            for fly in d.animals:
                ids = np.flatnonzero(d.ids == fly)
                m = use[ids]
                separate = np.concatenate([err[j, separated(start, use[j], n)] for j in ids])
                rows.append(
                    {
                        "fly": fly,
                        "group": name,
                        "seconds": n / 10,
                        "n": m.sum(),
                        "unit": mae(wrap(y[ids][m] - net[ids][m])),
                        "static_mae": mae(static_error[ids][m]),
                        "gain_one": mae(fixed[ids][m]),
                        "mae": mae(err[ids][m]),
                        "disjoint": mae(separate),
                    }
                )
    save("return_observation_dynamic_time.csv", rows)


def nested(d, scales):
    r = [
        row for row in select("return_crossings", dataset="angle") if np.isfinite(float(row["e0"]))
    ]
    ev = Returns(
        column(r, "record").astype(int) - 1,
        column(r, "frame").astype(int),
        column(r, "crossing_frame"),
        column(r, "sign"),
        column(r, "e0"),
        column(r, "min_quality"),
    )
    fly = d.ids[ev.record]
    found, left, right = outer_times(d, ev, 20)
    right = np.where(found, right, ev.end)
    m = found & (pair_quality(d, ev, left, right, 0) > 0.125)
    angle = response(d.p, 0.2)
    inner = ev.error.copy()
    outer = wrap(ev.at(d.b, right) - d.b[ev.record, left])
    net = ev.at(d.p, ev.end) - d.p[ev.record, ev.start]
    assert abs(net).max() < 1e-6
    for fold, g in enumerate(scales):
        mask = ev.start // 2400 == fold
        y = phase(angle, g[:, None])
        inner[mask] = wrap(inner[mask] - (ev.at(y, ev.end) - y[ev.record, ev.start])[mask])
        outer[mask] = wrap(outer[mask] - (ev.at(y, right) - y[ev.record, left])[mask])
    pairs = comparisons(ev, m)
    stats = assess(fly, pairs, inner, outer, "all", 2, 0, "dynamic")
    stats += assess(
        fly,
        comparisons(ev, disjoint(ev, m, left, right)),
        inner,
        outer,
        "disjoint",
        2,
        0,
        "dynamic",
    )
    save("return_observation_dynamic_nested.csv", stats)
    save(
        "return_observation_dynamic_events.csv",
        [
            {
                "fly": fly[j],
                "record": ev.record[j] + 1,
                "outer_start": left[j],
                "start": ev.start[j],
                "end": ev.end[j],
                "outer_end": right[j],
                "inner": inner[j],
                "outer": outer[j],
                "g": scales[ev.start[j] // 2400, ev.record[j]],
            }
            for j in pairs
        ],
    )


def cues(folder):
    rows = []
    matches = []
    for fly in range(1, 16):
        p, b, q, amp, block, cue = load_cue(folder / f"{fly:02}.npz", "vm")
        angle = response(p[None, :], 0.2)[0]
        travel = np.cumsum(abs(np.diff(p, prepend=p[0])))
        displacement = np.zeros_like(p)
        for ct in (1, 2, 3):
            t = np.arange(20, len(p) - 40)
            ok = (
                (cue[t] == ct) & (block[t - 20] == block[t + 40]) & (q[t] > 0.5) & (q[t + 20] > 0.5)
            )
            g = gain(angle[t + 20] - angle[t], b[t + 20] - b[t], ok)
            y = phase(angle, g)
            displacement[cue == ct] = y[cue == ct]
            for n in [10, 20, 40]:
                a = np.arange(5, len(p) - n - 5)
                z = a + n
                m = (cue[a] == ct) & (block[a - 5] == block[z + 5]) & (q[a] > 0.5) & (q[z] > 0.5)
                m &= (abs(p[z] - p[a]) < 10) & (travel[z] - travel[a] > 3 * n)
                e = wrap(b[z] - b[a] - y[z] + y[a])
                rows.append(
                    {
                        "fly": fly,
                        "cue": ct,
                        "seconds": n / 10,
                        "g": g,
                        "n": m.sum(),
                        "mae": mae(e[m]),
                    }
                )
        dx = np.diff(p[t[:, None] + np.arange(21)], axis=1)
        x = dx.sum(1)
        s = abs(dx).sum(1)
        strength = amp[t[:, None] + np.arange(21)].min(1)
        score = np.minimum(q[t], q[t + 20])
        good = (block[t - 20] == block[t + 40]) & (score > 0.5) & (abs(x) < 10) & (s > 60)
        design = [
            x / 6,
            s / 25,
            abs(dx).max(1) / 6,
            abs(dx[:, [0, -1]]).mean(1) / 4,
            score / 0.1,
            np.log(np.maximum(strength, 0.001)) / 0.4,
        ]
        err = wrap(b[t + 20] - b[t] - displacement[t + 20] + displacement[t])
        matches.extend(
            match_cues(
                fly,
                "dynamic",
                {"quality": design},
                err,
                good & (cue[t] == 1),
                good & (cue[t] == 3),
                t,
            )
        )
    save("return_observation_dynamic_cues.csv", rows)
    save("return_observation_dynamic_matches.csv", matches)


def main(path, folder):
    d = Windows(*load(path), lag=0)
    pred, scales = block_predictions(d)
    stop_curves(d)
    curves(d, pred)
    nested(d, scales)
    cues(folder)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
