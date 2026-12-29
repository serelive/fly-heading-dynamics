"""Does instantaneous phase identify the heading retained after a virtual stop?

Run after noise_return_closure.py, from the repository root:
    python scripts/noise_return_memory.py Noorman2024.mat

Give the systems the exact piecewise-linear ball heading used to find the
crossings. Between samples the velocity is constant. The last interval is
truncated at the crossing, so every noiseless command has exactly zero net
turn. Branch the full state at BOTH endpoints, independently removing all
external turn and perturbation inputs. No fluorescence model is used here.
"""

import sys
from dataclasses import dataclass

import numpy as np
from connection_tuning import rebalance
from equilibrium import vertices
from noise_behavior import load, wrap
from noise_mechanisms import SEED, save
from noise_return import Windows, gain, mae
from noise_summary import column, select
from noorman_replay import TAU, ring
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from fly_heading_dynamics import advance
from fly_heading_dynamics.simulation import INPUT_SCALE, population_vector, set_speed
from fly_heading_dynamics.turner_evans_core import f_mat

RUN_IN = 20  # two seconds before the inner crossing
FRAME = 0.1


@dataclass
class Returns:
    record: np.ndarray
    start: np.ndarray
    end: np.ndarray
    sign: np.ndarray
    error: np.ndarray
    quality: np.ndarray

    @classmethod
    def read(cls, data, dataset="angle"):
        rows = [
            x
            for x in select("return_crossings", dataset=dataset)
            if x["e2"] and np.isfinite(float(x["e2"]))
        ]
        record = column(rows, "record").astype(int) - 1
        start = column(rows, "frame").astype(int)
        end = column(rows, "crossing_frame")
        result = cls(
            record,
            start,
            end,
            column(rows, "sign"),
            column(rows, "e2"),
            column(rows, "min_quality"),
        )
        np.testing.assert_array_equal(data.ids[record], column(rows, "fly"))
        np.testing.assert_allclose(result.at(data.p, end), data.p[record, start], atol=1e-7, rtol=0)
        pva = result.at(data.b, end + 2) - data.b[record, start + 2]
        np.testing.assert_allclose(wrap(pva - result.error), 0, atol=1e-7)
        return result

    def at(self, signal, frames):
        left = np.floor(frames).astype(int)
        value = signal[self.record, left]
        return value + (frames - left) * (signal[self.record, left + 1] - value)

    def heldout_gain(self, data):
        # Fit each 20-min trial outside the 4-min block containing the start.
        # Exclude 20 s on each side for the enclosing trajectories and smoothing.
        result = np.zeros(len(self.start))
        for fold in range(5):
            valid = (data.t + 20 < 2400 * fold - 200) | (data.t >= 2400 * (fold + 1) + 200)
            fit = data.good & valid & (abs(data.x) >= 10)
            g = gain(data.x, data.y, fit)
            selected = self.start // 2400 == fold
            result[selected] = g[self.record[selected]]
        assert np.all(np.isfinite(result))
        return result

    def commands(self, data):
        frames = np.arange(-RUN_IN, int(np.ceil((self.end - self.start).max())) + 1)
        positions = data.p[self.record[:, None], self.start[:, None] + frames]
        speed = np.diff(positions, axis=1) / FRAME
        duration = np.clip(self.end[:, None] - self.start[:, None] - frames[:-1], 0, 1) * FRAME
        np.testing.assert_allclose((speed * duration)[:, RUN_IN:].sum(1), 0, atol=1e-7)
        return speed, duration


class Tuned:
    name = "tuned"

    def __init__(self):
        self.net = rebalance()
        self.points = vertices(self.net)
        self.feedback = self.net.fullconn[:54, 54:].T.copy()
        self.forward = self.net.fullconn[54:, :54].T.copy()
        self.rate = np.r_[np.ones(54), np.full(18, 1.2)] / self.net.tau
        # Exact in a linear neutral coordinate within one active set, approximate
        # for E-PG phase. The input affects P-EN first, so E-PG velocity is continuous.
        self.tau_eff = self.net.tau / (1 + 1.2)
        self.vector = np.exp(1j * self.net.pos_wedge)
        self.vertex_z = population_vector(self.points, self.net)[0]

    def segment(self, degrees):
        # Intersection of the requested ray with an equilibrium line segment.
        vectors = self.vertex_z
        phase = (degrees - np.angle(vectors[0], deg=True)) % 360
        k = np.minimum(17, np.floor(phase / 20).astype(int))
        angle = np.deg2rad(phase - 20 * k)
        a = abs(vectors[k]) * np.sin(angle)
        b = abs(vectors[k + 1]) * np.sin(np.deg2rad(20) - angle)
        return k, a / (a + b)

    def initial(self, degrees):
        k, fraction = self.segment(degrees)
        weight = fraction[:, None]
        return (1 - weight) * self.points[k] + weight * self.points[k + 1]

    def remap(self, heading):
        """Map a signed PVA readout onto a uniform coordinate along each edge.

        This is a static change of scale. Off the equilibrium ring it uses
        phase only, so it cannot model any hidden activity in P-EN.
        """
        k, fraction = self.segment(-heading)
        return -(np.angle(self.vertex_z[0], deg=True) + 20 * (k + fraction))

    def derivative(self, state, drive):
        rhs = np.empty_like(state)
        rhs[:, :54] = state[:, 54:] @ self.feedback + self.net.off_eb
        rhs[:, 54:] = state[:, :54] @ self.forward + 1
        rhs[:, 54:63] += np.maximum(drive, 0) / INPUT_SCALE
        rhs[:, 63:] += np.maximum(-drive, 0) / INPUT_SCALE
        return (np.maximum(rhs, 0) - state) * self.rate

    def phase_speed(self, state):
        change = self.derivative(state, np.zeros((len(state), 1)))
        dz = change[:, :54] @ self.vector
        return -np.rad2deg(np.imag(dz / (state[:, :54] @ self.vector)))

    def read(self, state):
        z, strength = population_vector(state, self.net)
        if not np.all(strength > 0.125):
            raise ValueError("Lost the E-PG bump")
        return -np.angle(z, deg=True)


class Noorman:
    """Use psi of the published single-ring state h, as in simM.m."""

    def __init__(self, n):
        self.name = f"ring{n}"
        _, self.sym, self.asym, self.vector, self.scale = ring(n, 4)
        self.inhibition = self.sym[0].sum()

    def initial(self, degrees):
        # Even N and JE=4 give zero threshold offset for every orientation.
        shape = np.cos(np.angle(self.vector) - np.deg2rad(degrees[:, None]))
        norm = np.maximum(shape, 0).mean(axis=1, keepdims=True)
        return -shape / (self.inhibition * norm)

    def derivative(self, state, drive):
        rate = np.maximum(state, 0)
        return (1 - state + rate @ self.sym.T + drive / self.scale * (rate @ self.asym.T)) / TAU

    def read(self, state):
        z = state @ self.vector
        if not np.all(abs(z) > 1e-7):
            raise ValueError("Lost the single-ring bump")
        return -np.angle(z, deg=True)


def interval(model, state, speed, duration, steps):
    """RK4 on a constant command; duration can differ across rows."""
    drive = -np.deg2rad(speed[:, None])
    dt = duration[:, None] / steps
    for _ in range(steps):
        k1 = model.derivative(state, drive)
        k2 = model.derivative(state + dt * 0.5 * k1, drive)
        k3 = model.derivative(state + dt * 0.5 * k2, drive)
        k4 = model.derivative(state + dt * k3, drive)
        state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def retain(model, pair, steps):
    """Read the two endpoints independently, both immediately and after relaxation."""
    state = np.vstack(pair)
    zero = np.zeros(len(state))
    duration = np.full(len(state), FRAME)
    results = {}
    if isinstance(model, Tuned):
        v_start, v_end = np.split(model.phase_speed(state), 2)
        results["prediction"] = model.tau_eff * (v_end - v_start)
    if isinstance(model, Noorman):
        first, last = np.split(model.read(np.maximum(state, 0)), 2)
        results["rate_phase"] = wrap(last - first)
    for frame in range(31):
        if frame in (0, 2, 10, 20, 30):
            first, last = np.split(model.read(state), 2)
            results[frame] = wrap(last - first)
            if isinstance(model, Tuned) and frame in (0, 30):
                results[f"remap_{frame}"] = wrap(model.remap(last) - model.remap(first))
        if frame < 30:
            interval(model, state, zero, duration, steps)
    maximum_rate = abs(model.derivative(state, zero[:, None])).max()
    return results, maximum_rate


def replay(model, degrees, speed, duration, history, steps=40):
    # Longest trials first, so completed trials leave the integration batch.
    length = np.count_nonzero(duration, axis=1)
    order = np.argsort(-length)
    speed, duration = speed[order], duration[order]
    n_active = np.sum(duration > 0, axis=0)
    state = model.initial(degrees[order])
    np.testing.assert_allclose(wrap(model.read(state) + degrees[order]), 0, atol=1e-8)
    np.testing.assert_allclose(model.derivative(state, np.zeros((len(state), 1))), 0, atol=1e-10)
    if history:
        for t in range(RUN_IN):
            interval(model, state, speed[:, t], duration[:, t], steps)
    start = state.copy()
    for t in range(RUN_IN, speed.shape[1]):
        n = n_active[t]
        if n == 0:
            break
        interval(model, state[:n], speed[:n, t], duration[:n, t], steps)
    snapshots, rate = retain(model, (start, state), steps)
    return {t: x[order.argsort()] for t, x in snapshots.items()}, rate


def check_coordinate(model):
    """Calibrate an alternative angle by the local response to slow turns.

    The left zero mode is scaled by each edge's 20-degree extent. Its
    projection annihilates motion generated by the undriven Jacobian, so
    the projected speed depends only on the input while this set is active.
    The two one-sided derivatives refer to opposite turn directions.
    """
    rows = []
    fractions = np.linspace(0, 1, 10001)
    for index, (start, end) in enumerate(zip(model.points[:-1], model.points[1:], strict=True)):
        active = (start + end) > 0
        jac = (active[:, None] * model.net.fullconn - np.eye(72)) * model.rate[:, None]
        u, singular, _ = np.linalg.svd(jac)
        assert singular[-2] > 1e-3 and singular[-1] < 1e-10
        mode = u[:, -1]
        mode *= 20 / (mode @ (end - start))
        np.testing.assert_allclose(mode @ jac, 0, atol=1e-9)
        drive = mode[54:] * model.rate[54:] * active[54:] * np.deg2rad(1) / INPUT_SCALE
        left, right = drive[:9].sum(), -drive[9:].sum()
        z0, z1 = model.vertex_z[index : index + 2]
        angle = np.angle(((1 - fractions) * z0 + fractions * z1) / z0, deg=True)
        assert np.imag(z0.conjugate() * z1) > 0
        np.testing.assert_allclose(angle[[0, -1]], [0, 20], atol=1e-9)
        signed = -np.angle(z0, deg=True) - angle
        calibrated = model.remap(signed)
        np.testing.assert_allclose(
            wrap(calibrated + np.angle(z0, deg=True) + 20 * fractions), 0, atol=1e-8
        )
        rows.append(
            {
                "segment": index + 1,
                "positive_gain": left,
                "negative_gain": right,
                "max_abs_pva_minus_coordinate": abs(angle - 20 * fractions).max(),
                "min_pva_slope": np.diff(angle).min() * (len(fractions) - 1) / 20,
                "max_pva_slope": np.diff(angle).max() * (len(fractions) - 1) / 20,
            }
        )
    gains = np.r_[column(rows, "positive_gain"), column(rows, "negative_gain")]
    assert np.ptp(gains) < 1e-9
    save("return_coordinate.csv", rows)


def turn_back(model):
    """Stop after +90 and -90 deg commands for 40 equilibrated starting angles."""
    degrees = np.arange(40, dtype=float)
    initial = model.initial(degrees)
    rows = []
    for sign in (1, -1):
        state = initial.copy()
        for direction in (sign, -sign):
            interval(model, state, np.full(40, direction * 90), np.ones(40), 800)
        snapshots, rate = retain(model, (initial, state), 80)
        assert rate < 1e-5
        for j, start in enumerate(degrees):
            rows.append(
                {
                    "start_PVA": start,
                    "outward_dps": sign * 90,
                    "return_dps": -sign * 90,
                    "instant": snapshots[0][j],
                    "after_200ms": snapshots[2][j],
                    "after_3s": snapshots[30][j],
                }
            )
    save("return_symmetric.csv", rows)


def matched_memory(model):
    """Choose stop times so the two approaches relax to one common equilibrium."""
    net = model.net
    origin = model.points[0]
    axis = origin[:54] @ model.vector
    rows = []
    for sign in (1, -1):
        set_speed(net, sign * 90)
        solution = solve_ivp(
            lambda t, y: f_mat(t, y, net),
            (0, 1.6),
            model.points[(-6 * sign) % 18],
            dense_output=True,
            max_step=0.002,
            rtol=1e-10,
            atol=1e-12,
        )
        assert solution.success

        def release(t, trajectory=solution.sol):
            return advance(net, trajectory(t), 3, 0, tight=True)

        def relaxed_angle(t):
            return np.angle((release(t)[-1, :54] @ model.vector) / axis, deg=True)

        stop = brentq(relaxed_angle, 1.1, 1.6, xtol=1e-9)
        state = release(stop)
        assert abs(state[-1] - origin).max() < 1e-7
        phase = np.angle((state[:, :54] @ model.vector) / axis, deg=True)
        for j, value in enumerate(phase):
            rows.append(
                {
                    "condition": "matched_rest",
                    "speed": sign * 90,
                    "seconds": j / 50,
                    "degrees": value,
                    "approach_s": stop,
                }
            )
    return rows


def approach(model):
    """An exact same-phase comparison integrated independently with adaptive RK45."""
    net = model.net
    at_zero = model.points[0]
    readout = np.exp(1j * net.pos_wedge)
    axis = at_zero[:54] @ readout

    def crossing(t, y):
        return ((y[:54] @ readout) / axis).imag

    crossing.terminal = True
    rows = []
    for magnitude in (30, 60, 90, 120, 180):
        for sign in (1, -1):
            speed = sign * magnitude
            set_speed(net, speed)
            start = model.points[(-6 * sign) % 18]
            sol = solve_ivp(
                lambda t, y: f_mat(t, y, net),
                (0, 300 / magnitude),
                start,
                events=crossing,
                max_step=0.004,
                rtol=1e-9,
                atol=1e-12,
            )
            assert sol.status == 1
            at_crossing = sol.y[:, -1].copy()
            for condition in ("trajectory", "identical_EPG", "equilibrium_PEN"):
                state = at_crossing.copy()
                if condition == "identical_EPG":
                    state[:54] = at_zero[:54]
                if condition == "equilibrium_PEN":
                    state[54:] = at_zero[54:]
                path = advance(net, state, 3, 0, tight=True)
                phase = np.angle((path[:, :54] @ readout) / axis, deg=True)
                assert abs(phase[0]) < 1e-8 and abs(phase[-1] - phase[100]) < 0.001
                for index, value in enumerate(phase):
                    rows.append(
                        {
                            "condition": condition,
                            "speed": speed,
                            "seconds": index / 50,
                            "degrees": value,
                            "approach_s": sol.t[-1],
                        }
                    )
    rows.extend(matched_memory(model))
    save("return_same_phase.csv", rows)


def describe(fly, observed, protocol, model, snapshots, rate):
    immediate = snapshots[0]
    settled = snapshots[30]
    shift = wrap(immediate - settled)
    convergence = abs(wrap(settled - snapshots[20]))
    assert convergence.max() < 0.01 and rate < 1e-4, (convergence.max(), rate)
    rows = []
    for animal in np.unique(fly):
        m = fly == animal
        corrected = np.nan
        if "prediction" in snapshots:
            corrected = mae(wrap(shift[m] + snapshots["prediction"][m]))
        rows.append(
            {
                "protocol": protocol,
                "model": model.name,
                "fly": animal,
                "events": m.sum(),
                "fly_mae": mae(observed[m]),
                "instant_mae": mae(immediate[m]),
                "after_200ms_mae": mae(snapshots[2][m]),
                "after_1s_mae": mae(snapshots[10][m]),
                "settled_mae": mae(settled[m]),
                "change_mae": mae(shift[m]),
                "change_p95": np.quantile(abs(shift[m]), 0.95),
                "prediction_error": corrected,
                "remapped_instant_mae": mae(snapshots["remap_0"][m])
                if "remap_0" in snapshots
                else np.nan,
                "remapped_settled_mae": mae(snapshots["remap_30"][m])
                if "remap_30" in snapshots
                else np.nan,
                "positive_rate_mae": mae(snapshots.get("rate_phase", immediate)[m]),
                "max_change_2_to_3s": convergence[m].max(),
                "max_rate_all_states": rate,
            }
        )
    print(
        model.name,
        protocol,
        np.round(
            [
                np.median(column(rows, a))
                for a in ["instant_mae", "settled_mae", "change_mae", "prediction_error"]
            ],
            4,
        ),
        "max convergence",
        convergence.max(),
        "rate",
        rate,
        flush=True,
    )
    return rows


def main(path):
    data = Windows(*load(path))
    events = Returns.read(data)
    raw, duration = events.commands(data)
    g = events.heldout_gain(data)
    scaled = raw * g[:, None]
    rng = np.random.default_rng(SEED)
    degrees = rng.uniform(0, 360, len(events.record))
    # Sensitivity only: the same illustrative additive and gain perturbations as in
    # noise_network.py, per 100 ms command. No tuning to these return events.
    noisy = scaled + 16 * rng.normal(size=raw.shape) + 0.5 * raw * rng.normal(size=raw.shape)
    rows = []
    checks = []
    for model in (Tuned(), Noorman(6), Noorman(16)):
        if isinstance(model, Tuned):
            check_coordinate(model)
            approach(model)
            turn_back(model)
        for protocol, speed, history in [
            ("history", raw, True),
            ("equilibrium", raw, False),
            ("gain", scaled, True),
            ("perturbed", noisy, True),
        ]:
            result, rate = replay(model, degrees, speed, duration, history)
            rows += describe(data.ids[events.record], events.error, protocol, model, result, rate)
            if protocol == "history":
                check = np.arange(0, len(raw), 17)
                finer, _ = replay(
                    model, degrees[check], raw[check], duration[check], True, steps=80
                )
                for t in (0, 30):
                    diff = abs(wrap(finer[t] - result[t][check]))
                    checks.append(
                        {
                            "model": model.name,
                            "relax_s": t / 10,
                            "events": len(diff),
                            "mean_abs_step_difference": diff.mean(),
                            "max_abs_step_difference": diff.max(),
                        }
                    )
        if isinstance(model, Tuned):
            for angle in (0, 10, 20, 30):
                grid = np.full(len(degrees), angle)
                result, rate = replay(model, grid, raw, duration, True)
                rows += describe(
                    data.ids[events.record], events.error, f"phase_{angle}", model, result, rate
                )
    save("return_retention.csv", rows)
    save("return_retention_checks.csv", checks)


if __name__ == "__main__":
    main(sys.argv[1])
