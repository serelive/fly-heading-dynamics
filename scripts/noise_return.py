"""Diagnostics for errors on net-small, movement-rich dark epochs.

Run from the project root with the Noorman et al. 2024 MAT file as the only
argument. The fixed grid reproduces noise_trial_gain.py. Inference is by fly.
"""

import sys
from dataclasses import dataclass

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save
from scipy.io import loadmat
from scipy.spatial.distance import cdist


def mean(a):
    return np.mean(a) if len(a) else np.nan


def mae(a):
    return mean(abs(a))


def balanced_split(trial, quality):
    """Within a trial drop the middle rank if odd, keeping exactly balanced halves."""
    low = np.zeros(len(trial), dtype=bool)
    high = low.copy()
    for record in np.unique(trial):
        loc = np.flatnonzero(trial == record)
        n = len(loc) // 2
        if n:
            ordered = loc[np.argsort(quality[loc], kind="stable")]
            low[ordered[:n]] = True
            high[ordered[-n:]] = True
    return low, high


def gain(x, y, use):
    denom = np.sum(np.where(use, x**2, 0), axis=-1)
    num = np.sum(np.where(use, x * y, 0), axis=-1)
    return np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)


def roi_vectors(path, b):
    data = loadmat(path, simplify_cells=True)["DarkData"]
    weights = np.exp(1j * data["WedgeCenters"])
    halves = [np.einsum("i,ijt->tj", weights[k::2], data["ROI_Data_Dfof"][k::2]) for k in range(2)]
    np.testing.assert_allclose(wrap(-np.angle(sum(halves), deg=True) - b), 0, atol=1e-8)
    return halves


@dataclass
class Windows:
    ids: np.ndarray
    v: np.ndarray
    f: np.ndarray
    p: np.ndarray
    b: np.ndarray
    r: np.ndarray
    offset: int = 0
    lag: int = 2
    cutoff: float = 0.125
    speed_reference: bool = False

    def __post_init__(self):
        self.t = t = np.arange(30 + self.offset, self.p.shape[1] - 26, 20)
        if self.speed_reference:
            inc = (self.v[:, 1:] + self.v[:, :-1]) * 0.05
            self.p = np.pad(np.cumsum(inc, axis=1), ((0, 0), (1, 0)))
        self.x = self.p[:, t + 20] - self.p[:, t]
        self.y = self.b[:, t + 20 + self.lag] - self.b[:, t + self.lag]
        self.speed = self.v[:, t[:, None] + np.arange(21)]
        self.travel = np.trapezoid(abs(self.speed), dx=0.1, axis=-1)
        self.good = (self.r[:, t + self.lag] > self.cutoff) & (
            self.r[:, t + self.lag + 20] > self.cutoff
        )
        if not self.speed_reference:
            self.good &= ~np.isin(self.ids, [377, 378])[:, None]
        self.g = gain(self.x, self.y, self.good)
        self.err = wrap(self.y - self.g[:, None] * self.x)
        self.near = self.good & (abs(self.x) < 10)
        self.back = self.near & (self.travel > 60)
        self.quiet = self.near & (self.travel < 10)
        self.animals = np.unique(self.ids[self.good.any(1)])

    def groups(self):
        still = (self.v == 0) & (self.f == 0)
        stopped = np.logical_and.reduce([still[:, self.t + d] for d in range(-5, 23)])
        return {
            "back": self.back,
            "quiet": self.quiet,
            "still": self.good & stopped,
            "directed": self.good & (self.travel > 60) & (abs(self.x) > 30),
        }


def extend(d, i, k, extra, phase=None):
    """New endpoints only. The physical motion during both flanks is included."""
    first = k - extra
    last = k + 20 + extra
    keep = (first >= 0) & (last + d.lag < d.b.shape[1])
    first = np.maximum(first, 0)
    last = np.minimum(last, d.b.shape[1] - 1 - d.lag)
    keep &= (d.r[i, first + d.lag] > d.cutoff) & (d.r[i, last + d.lag] > d.cutoff)
    change = d.p[i, last] - d.p[i, first]
    signal = d.b if phase is None else phase
    shift = signal[i, last + d.lag] - signal[i, first + d.lag]
    return keep, wrap(shift - d.g[i] * change)


def direction(d, i, k):
    path = d.p[i[:, None], k[:, None] + np.arange(21)] - d.p[i, k, None]
    peak = path[np.arange(len(i)), np.argmax(abs(path), axis=1)]
    length = abs(np.diff(path, axis=1)).sum(1)
    two_legs = abs(peak) + abs(path[:, -1] - peak)
    clear = (abs(peak) >= 30) & (two_legs >= 0.7 * length)
    return peak, clear


def checks(d, tag):
    checks = []
    for animal in d.animals:
        i, j = np.where(d.back & (d.ids == animal)[:, None])
        k = d.t[j]
        phase = k + d.lag
        peak, clear = direction(d, i, k)
        rmin = d.r[i[:, None], phase[:, None] + np.arange(21)].min(1)
        err = d.err[i, j]
        weak, strong = balanced_split(i, rmin)
        prior = d.r[i[:, None], phase[:, None] + np.arange(-20, -10)].mean(1)
        early, late = balanced_split(i, prior)
        ok, outer = extend(d, i, k, 20)
        bothstill = (d.v[i, k] == 0) & (d.v[i, k + 20] == 0)
        row = {
            "test": tag,
            "fly": animal,
            "n": len(k),
            "mae": mae(err),
            "quiet": mae(d.err[(d.ids == animal)[:, None] & d.quiet]),
            "median": np.median(abs(err)),
            "path": np.median(d.travel[i, j]),
            "excursion": np.median(abs(peak)),
            "strict_n": clear.sum(),
            "strict_mae": mae(err[clear]),
            "strict_bias": mean((np.sign(peak) * err)[clear]),
            "near_n": sum(abs(d.x[i, j]) < 2),
            "near": mae(err[abs(d.x[i, j]) < 2]),
            "zero_shift": mae(wrap(d.y[i, j])),
            "proj": mean(err * np.sign(peak)),
            "side": mean(err * peak > 0),
            "bothstill": bothstill.sum(),
            "weak": mae(err[weak]),
            "strong": mae(err[strong]),
            "before_low": mae(err[early]),
            "before_high": mae(err[late]),
            "outer_n": ok.sum(),
            "agree": mean(err[ok] * outer[ok] > 0),
        }
        checks.append(row)
    return checks


def summarize(d, halves):
    pooled, qual, persistence, events = [], [], [], []
    angles = [-np.angle(z, deg=True) for z in halves]
    for label, mask in d.groups().items():
        for animal in d.animals:
            i, j = np.where(mask & (d.ids == animal)[:, None])
            k = d.t[j]
            start = k + d.lag
            index = start[:, None] + np.arange(21)
            x, y = d.x[i, j], d.y[i, j]
            err = d.err[i, j]
            pred = d.g[i] * x
            z0, z1 = [wrap(z[i, start + 20] - z[i, start] - pred) for z in angles]
            gap = abs(wrap(z0 - z1))
            rr = d.r[i[:, None], index]
            level = rr.min(1)
            strength_before = d.r[i[:, None], start[:, None] + np.arange(-20, -10)].mean(1)
            walk = abs(d.f[i[:, None], k[:, None] + np.arange(21)]).mean(1)
            travel = d.travel[i, j]
            good, outer = extend(d, i, k, 20)
            signed = np.sin(np.deg2rad(err)) * np.sin(np.deg2rad(outer))
            pooled.append(
                {
                    "fly": animal,
                    "group": label,
                    "n": len(i),
                    "mae": mae(err),
                    "median": np.median(abs(err)),
                    "signed": mean(err),
                    "fraction30": mean(abs(err) > 30),
                    "gap": mean(gap),
                    "same": mean(z0 * z1 > 0),
                    "agree_n": sum(gap < 10),
                    "agree_mae": mae(err[gap < 10]),
                    "strength": mean(level),
                    "strong_n": sum(level > 0.2),
                    "strong_mae": mae(err[level > 0.2]),
                    "loss": mean(1 - np.cos(np.deg2rad(err))),
                }
            )
            if label not in ("quiet", "back"):
                continue
            for extra in [5, 10, 15, 20, 30, 50]:
                valid, expanded = extend(d, i, k, extra)
                # Same trial, 30 s displaced in time. Require a common set of events.
                moved = np.where(k + 320 + extra + d.lag < d.p.shape[1], k + 300, k - 300)
                valid_shift, shuffled = extend(d, i, moved, extra)
                common = valid & valid_shift
                a = np.sin(np.deg2rad(err[valid]))
                b = np.sin(np.deg2rad(expanded[valid]))
                _, second = extend(d, i, k, extra, angles[1])
                persistence.append(
                    {
                        "fly": animal,
                        "group": label,
                        "extra": extra / 10,
                        "n": valid.sum(),
                        "agree": mean(err[valid] * expanded[valid] > 0),
                        "cross_roi": mean(z0[valid] * second[valid] > 0),
                        "circular_corr": np.corrcoef(a, b)[0, 1],
                        "same_n": common.sum(),
                        "observed": mean(err[common] * expanded[common] > 0),
                        "placebo": mean(err[common] * shuffled[common] > 0),
                    }
                )
            if label != "back":
                continue
            peak, clear = direction(d, i, k)
            for m, trial in enumerate(i):
                events.append(
                    {
                        "fly": animal,
                        "record": int(trial) + 1,
                        "frame": int(k[m]),
                        "second": k[m] / 10,
                        "gain": d.g[trial],
                        "net": x[m],
                        "travel": travel[m],
                        "max_signed": peak[m],
                        "clear": int(clear[m]),
                        "phase_change": y[m],
                        "residual": err[m],
                        "readout_a": z0[m],
                        "readout_b": z1[m],
                        "min_R": level[m],
                        "prior_R": strength_before[m],
                        "outer": outer[m] if good[m] else np.nan,
                    }
                )
            # Split-ROI strength = unnormalized first harmonic amplitude in one set
            # of wedges. Compute the angular error in the complementary wedges.
            for name, values, outcome in [
                ("minimum", level, err),
                ("average", rr.mean(1), err),
                ("middle", rr[:, 7:14].mean(1), err),
                ("prior", strength_before, err),
                ("path", travel, err),
                ("forward", walk, err),
                ("A_to_B", abs(halves[0][i[:, None], index]).min(1), z1),
                ("B_to_A", abs(halves[1][i[:, None], index]).min(1), z0),
            ]:
                low, high = balanced_split(i, values)
                for part, which in [("low", low), ("high", high)]:
                    qual.append(
                        {
                            "fly": animal,
                            "metric": name,
                            "part": part,
                            "n": which.sum(),
                            "mae": mae(outcome[which]),
                            "fraction30": mean(abs(outcome[which]) > 30),
                            "gap": mean(gap[which]),
                            "meanR": mean(level[which]),
                            "path": mean(travel[which]),
                            "forward": mean(walk[which]),
                            "persistent": mean(signed[good & which]),
                            "outer_n": sum(good & which),
                            "outer_mae": mae(outer[good & which]),
                        }
                    )
    save("return_windows.csv", events)
    save("return_groups.csv", pooled)
    save("return_strength.csv", qual)
    save("return_persistence.csv", persistence)


def motion_matching(d):
    """Greedy 1:1 caliper matching without replacement inside each recording."""
    results = []
    for animal in d.animals:
        i, j = np.where(d.good & (d.ids == animal)[:, None])
        k = d.t[j]
        x = d.x[i, j]
        err = d.err[i, j]
        travel = d.travel[i, j]
        walk = abs(d.f[i[:, None], k[:, None] + np.arange(21)]).mean(1)
        ends = abs(d.speed[i, j][:, [0, -1]]).mean(1)
        peak = abs(d.speed[i, j]).max(1)
        q = d.r[i[:, None], k[:, None] + d.lag + np.arange(21)].min(1)
        back = d.back[i, j]
        weak = np.zeros_like(back)
        strong = np.zeros_like(back)
        weak[back], strong[back] = balanced_split(i[back], q[back])
        for label, first, second, features in [
            ("strength", weak, strong, [travel / 30, walk / 0.5, x / 8, ends / 40, k / 2400]),
            ("strength_close", weak, strong, [travel / 30, walk / 0.5, x / 8, ends / 40, k / 600]),
            ("quiet", back, d.quiet[i, j], [x / 4, walk / 0.3, q / 0.05]),
            (
                "directed",
                back,
                (abs(x) > 30) & (travel > 60),
                [travel / 15, walk / 0.3, q / 0.05, ends / 30, peak / 50],
            ),
            (
                "straight",
                back,
                (abs(x) > 0.75 * travel) & (travel > 60),
                [travel / 20, walk / 0.4, q / 0.07, ends / 35, peak / 60],
            ),
        ]:
            design = np.column_stack(features)
            chosen = []
            for trial in np.unique(i):
                left = np.flatnonzero(first & (i == trial))
                right = np.flatnonzero(second & (i == trial))
                if not len(left) or not len(right):
                    continue
                dist = cdist(design[left], design[right], metric="chebyshev")
                a, b = np.where(dist <= 1)
                taken = set()
                for m in np.argsort(dist[a, b]):
                    source, target = left[a[m]], right[b[m]]
                    if (
                        source not in taken
                        and target not in taken
                        and abs(k[source] - k[target]) > 20
                    ):
                        chosen.append((source, target))
                        taken.update((source, target))
            if not chosen:
                continue
            a, b = np.array(chosen).T
            results.append(
                {
                    "fly": animal,
                    "match": label,
                    "n": len(a),
                    "first": mae(err[a]),
                    "second": mae(err[b]),
                    "delta": mean(abs(err[a]) - abs(err[b])),
                    "first_R": mean(q[a]),
                    "second_R": mean(q[b]),
                    "first_path": mean(travel[a]),
                    "second_path": mean(travel[b]),
                    "first_walk": mean(walk[a]),
                    "second_walk": mean(walk[b]),
                }
            )
    return results


def rest_bouts(d):
    """Identify activity between two actual rests; time here is not fixed at 2 s."""
    still = (d.v == 0) & (d.f == 0)
    rows = []
    for quiet_frames in [5, 10, 15, 20]:
        for trial, animal in enumerate(d.ids):
            if animal not in d.animals:
                continue
            changes = np.diff(np.r_[False, still[trial], False].astype(int))
            starts = np.flatnonzero(changes == 1)
            ends = np.flatnonzero(changes == -1) - 1
            enough = ends - starts >= quiet_frames
            left = ends[enough][:-1]
            right = starts[enough][1:]
            for a, b in zip(left, right, strict=True):
                if a < 30 or not 5 <= b - a <= 100:
                    continue
                path = np.trapezoid(abs(d.v[trial, a : b + 1]), dx=0.1)
                net = d.p[trial, b] - d.p[trial, a]
                if abs(net) >= 10 or path <= 60:
                    continue
                # Early readout with normal lag. Late calcium observations are themselves
                # inside rest. For 1.5 s rests even the +/-0.5 s smoother fits inside.
                step = min(quiet_frames, 10)
                start = a - step
                stop = b + step
                frames = [a + d.lag, b + d.lag, start, stop]
                if np.min(d.r[trial, frames]) <= d.cutoff:
                    continue
                assert still[trial, start : a + 1].all() and still[trial, b : stop + 1].all()
                early = wrap(d.b[trial, b + d.lag] - d.b[trial, a + d.lag] - d.g[trial] * net)
                late_net = d.p[trial, stop] - d.p[trial, start]
                late = wrap(d.b[trial, stop] - d.b[trial, start] - d.g[trial] * late_net)
                rows.append(
                    {
                        "fly": animal,
                        "record": trial + 1,
                        "left_frame": a,
                        "right_frame": b,
                        "rest_s": quiet_frames / 10,
                        "read_s": step / 10,
                        "active_s": (b - a) / 10,
                        "net": net,
                        "travel": path,
                        "early": early,
                        "late": late,
                        "same": int(early * late > 0),
                    }
                )
    save("return_stops.csv", rows)


def ridge(design, outcome, train, test):
    """Fixed modest ridge penalty. Center and scale using the training set only."""
    mu = design[train].mean(0)
    scale = design[train].std(0)
    z = (design - mu) / np.where(scale > 1e-9, scale, 1)
    a = z[train]
    y = outcome[train]
    beta = np.linalg.solve(a.T @ a + 0.03 * len(a) * np.eye(a.shape[1]), a.T @ (y - y.mean()))
    return y.mean() + z[test] @ beta


def held_out(d):
    rows = []
    for animal in d.animals:
        i, j = np.where(d.good & (d.ids == animal)[:, None])
        k = d.t[j]
        x, y = d.x[i, j], d.y[i, j]
        idx = k[:, None] + np.arange(21)
        path = d.p[i[:, None], idx]
        turns = np.diff(path, axis=1)
        directional = np.column_stack([turns.clip(min=0).sum(1), turns.clip(max=0).sum(1)])
        travel = d.travel[i, j]
        forward = d.f[i[:, None], idx]
        speed = d.speed[i, j]
        peak = abs(speed).max(1)
        rr = d.r[i[:, None], idx + d.lag]
        prior = d.r[i[:, None], k[:, None] + d.lag + np.arange(-20, -10)].mean(1)
        half = path[:, 10] - path[:, 0]
        end = abs(speed[:, [0, -1]]).mean(1)
        # Integrated finite-impulse-response basis and nonlinear interactions.
        shifts = np.arange(-10, 3)
        history = (
            d.p[i[:, None], k[:, None] + 20 + shifts]
            - d.p[i[:, None], k[:, None] + shifts]
            - x[:, None]
        )
        integ = np.trapezoid(speed, dx=0.1, axis=1)
        motion = np.column_stack(
            [
                history,
                integ - x,
                half - 0.5 * x,
                travel,
                abs(forward).mean(1),
                (turns * abs(turns)).sum(1),
                (turns * forward[:, 1:]).sum(1),
            ]
        )
        modulated = np.column_stack(
            [motion, (turns * rr[:, 1:]).sum(1), rr[:, 0] * x, rr[:, -1] * x]
        )
        amp = np.column_stack(
            [abs(x), travel, abs(half), peak, end, abs(forward).mean(1), abs(integ - x), k]
        )
        designs = {
            "motion": amp,
            "pre": np.column_stack([amp, prior]),
            "strength": np.column_stack([amp, rr.min(1), rr.mean(1)]),
        }
        out = {}
        for block in range(5):
            low = block * 2400
            high = low + 2400
            # Leave margins at both edges so no shared frames, including the 11-frame smoothing.
            train = (k + 30 < low) | (k - 25 >= high)
            test = (k - 25 >= low) & (k + 30 < high) & d.back[i, j]
            if not test.any():
                continue
            g = gain(d.x, d.y, d.good & ((d.t + 30 < low) | (d.t - 25 >= high)))
            err = wrap(y - g[i] * x)
            base = np.array([mean(abs(err[train & (i == tr)])) for tr in np.unique(i)])
            center = base[np.searchsorted(np.unique(i), i)]
            # Estimate separate clockwise and anticlockwise gains, by trial, with no intercept.
            # Decompose the same angle trajectory as in the one-gain model.
            two_gains = np.zeros(len(i))
            for record in np.unique(i[test]):
                fit = train & (i == record)
                hold = test & (i == record)
                coef = np.linalg.lstsq(directional[fit], y[fit], rcond=None)[0]
                two_gains[hold] = directional[hold] @ coef
            pred = {
                "gain": err[test],
                "left_right": wrap(y[test] - two_gains[test]),
                "history": wrap(err[test] - ridge(motion, err, train, test)),
                "gain_R": wrap(err[test] - ridge(modulated, err, train, test)),
                "abs_base": abs(err[test]) - center[test],
            }
            for label, design in designs.items():
                res = abs(err) - center
                pred[label] = res[test] - ridge(design, res, train, test)
            for key, value in pred.items():
                out.setdefault(key, []).extend(value)
        row = {"fly": animal, "n": len(out["gain"])}
        for key, values in out.items():
            row[key + "_mae"] = mae(np.asarray(values))
            row[key + "_mse"] = mean(np.square(values))
        rows.append(row)
    save("return_heldout.csv", rows)


def main(path):
    data = load(path)
    d = Windows(*data)
    halves = roi_vectors(path, d.b)
    summarize(d, halves)
    rest_bouts(d)
    matched = motion_matching(d)
    save("return_matched.csv", matched)
    grids = [dict(offset=0, **row) for row in matched]
    held_out(d)
    tests = checks(d, "main")
    assert sum(row["n"] for row in tests) == 1030
    np.testing.assert_allclose(np.median([row["mae"] for row in tests]), 16.446672746983342)
    for shift in range(1, 20):
        shifted = Windows(*data, offset=shift)
        tests.extend(checks(shifted, f"grid{shift}"))
        grids.extend(dict(offset=shift, **row) for row in motion_matching(shifted))
    save("return_match_grids.csv", grids)
    for lag in (0, 1, 3, 4):
        tests.extend(checks(Windows(*data, lag=lag), f"lag{lag}"))
    tests.extend(checks(Windows(*data, cutoff=0.2), "high"))
    tests.extend(checks(Windows(*data, speed_reference=True), "velocity10"))
    save("return_checks.csv", tests)


if __name__ == "__main__":
    main(sys.argv[1])
