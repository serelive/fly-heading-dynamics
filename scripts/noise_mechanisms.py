"""Controlled tests and paired 72-unit replays of behavioral fragments."""

import csv
import sys

import numpy as np
from fly_comparison import replay
from noise_paths import output_path

from fly_heading_dynamics import Network
from fly_heading_dynamics.simulation import INPUT_SCALE, population_vector

SEED = 27122026


def save(name, rows):
    with output_path(name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def controlled():
    # 20 Hz enables 50 ms independent knots. A common start is used to isolate unlocking.
    rng = np.random.default_rng(SEED)
    t = np.arange(281) / 20
    gate = np.clip((t - 2) * 10 + 0.5, 0, 1) - np.clip((t - 12) * 10 + 0.5, 0, 1)
    net = Network(1.0)
    rows = []
    examples = {}
    for interval in [0.05, 0.2, 1.0]:
        grid = np.arange(0, 14.001, interval)
        noise = np.array([np.interp(t, grid, z) for z in rng.normal(size=(40, len(grid)))])
        noise[:, (t < 2) | (t > 12)] = 0
        for speed in [12, 13, 14, 15, 15.5, 16, 17, 18] if interval == 0.2 else [15]:
            scales = [0, 2, 6, 15, 30, 50]
            inputs = np.vstack([speed * gate + sigma * noise for sigma in scales])
            phase = -np.rad2deg(np.unwrap(replay(net, inputs, 20)))
            phase -= phase[:, 0, None]
            for sigma, angles in zip(scales, np.split(phase, len(scales)), strict=True):
                endpoint = angles[:, -1]
                rows.append(
                    {
                        "interval_s": interval,
                        "speed": speed,
                        "sd": sigma,
                        "mean_endpoint": endpoint.mean(),
                        "mae_unwrapped": abs(endpoint - 10 * speed).mean(),
                        "crossed40": (angles.max(1) >= 40).mean(),
                        "ideal_sd": np.trapezoid(sigma * noise, t, axis=1).std(),
                    }
                )
                if speed == 15:
                    examples[f"dt{interval}_sd{sigma}"] = angles
            print(interval, speed, flush=True)
    save("unlock.csv", rows)
    np.savez_compressed(output_path("trajectories.npz"), time=t, **examples)


def network_run(net, initial, speed, drive_noise, group):
    # Independent Gaussian perturbations of current before rectification, held for 100 ms.
    state = initial.copy()
    forward = net.fullconn[54:, :54].T.copy()
    feedback = net.fullconn[:54, 54:].T.copy()
    dt = 0.005
    rate = dt * np.r_[np.ones(54), np.full(18, 1.2)] / net.tau
    drive = np.empty_like(state)

    def increment(y):
        rhs = np.empty_like(y)
        rhs[:, :54] = y[:, 54:] @ feedback
        rhs[:, 54:] = y[:, :54] @ forward
        return (np.maximum(rhs + drive, 0) - y) * rate

    angles = []
    minimum = np.ones(len(speed))
    for frame in range(speed.shape[1]):
        vector, strength = population_vector(state, net)
        minimum = np.minimum(minimum, strength)
        angles.append(np.angle(vector))
        if frame == speed.shape[1] - 1:
            break
        drive[:, :54] = net.off_eb
        if group in ("EPG", "both"):
            drive[:, :54] += drive_noise[:, frame, :54]
        base = speed[:, frame, None]
        change = speed[:, frame + 1, None] - base
        for k in range(20):
            velocity = -np.deg2rad(base + (k + 0.5) / 20 * change) / INPUT_SCALE
            drive[:, 54:63] = 1 + np.maximum(velocity, 0)
            drive[:, 63:] = 1 + np.maximum(-velocity, 0)
            if group in ("PEN", "both"):
                drive[:, 54:] += drive_noise[:, frame, -18:]
            state += increment(state + 0.5 * increment(state))
    phase = -np.rad2deg(np.unwrap(np.array(angles).T))
    return phase[:, -1] - phase[:, 0], minimum


if __name__ == "__main__" and sys.argv[1] == "control":
    controlled()
