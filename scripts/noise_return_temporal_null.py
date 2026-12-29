"""Can endpoint errors with a short correlation time mimic nested returns?

Usage after noise_return_persistence.py:
    python scripts/noise_return_temporal_null.py Noorman2024.mat

Use the exact same trials and crossings as the main analysis. For each
held-out trial and each candidate correlation time fit the scale of a
Gaussian angular perturbation on the OTHER four trials of that fly.
Match the mean absolute residual of the original, short events. Predict
both the wider interval error and the value of carrying the original
signed residual over to that interval, without fitting any wider intervals.
"""

import sys

import numpy as np
from noise_behavior import load
from noise_mechanisms import save
from noise_return import Windows, mae
from noise_return_memory import Returns
from noise_return_persistence import comparisons, filter_predictions, outer_times, pair_quality
from noise_summary import column, select
from scipy.optimize import brentq


def circular_mae(location, variance):
    """E |wrap(location + normal)| in degrees via Fourier series of |angle|.

    The odd harmonics give coefficients -4 / (pi * k**2) in radians.
    Check truncation using the smallest standard deviation at the fitted scales.
    """
    phase = np.deg2rad(location)
    half_var = 0.5 * np.deg2rad(1) ** 2 * variance
    terms = np.zeros_like(variance)
    for k in range(1, 103, 2):
        attenuation = np.exp(-half_var * k**2)
        terms += np.cos(k * phase) * attenuation / k**2
        if attenuation.max() < 1e-12:
            break
    return 90 - (720 / np.pi**2) * terms


def fit_scale(ev, fly, var, offset):
    def loss(s, center, expected, target):
        if s == 0:
            return mae(center) - target
        return np.mean(circular_mae(center, s * expected)) - target

    scale = np.empty(len(fly))
    for trial in np.unique(ev.record):
        test = ev.record == trial
        train = (fly == fly[test][0]) & ~test
        target = mae(ev.error[train])
        if not 0 <= mae(offset[train]) < target < 90:
            raise ValueError("Incompatible mean absolute error for scale calibration.")
        scale[test] = brentq(loss, 0, 1e8, args=(offset[train], var[train], target))
    return scale


def predict(ev, fly, left, right, subset, tau, indicator, offset, outer_offset):
    time = (ev.end - ev.start) * 0.1
    before = (ev.start - left) * 0.1
    after = (right - ev.end) * 0.1

    def increments(seconds):
        if np.isinf(tau):
            return seconds
        return -tau * np.expm1(-seconds / tau)

    short = increments(time)
    long = increments(time + before + after)
    # For stationary covariance C(t)=s*tau/2*exp(-abs(t)/tau), the covariance
    # of the two increments is var(short) times this coefficient. Its limit
    # as tau grows is the shared increment of a diffusion process.
    shared = 0.5 * (np.exp(-before / tau) + np.exp(-after / tau))
    remaining = long + short - 2 * shared * short
    scale = fit_scale(ev, fly, short, offset)
    if np.min(np.sqrt(np.minimum.reduce([short, long, remaining]) * scale)) < 4:
        raise ValueError("Check Fourier series convergence for this scale.")
    first = circular_mae(offset, scale * short)
    final = circular_mae(outer_offset, scale * long)
    corrected = circular_mae(outer_offset - offset, scale * remaining)
    for animal in np.unique(fly[subset]):
        m = subset[fly[subset] == animal]
        yield {
            "fly": animal,
            "events": len(m),
            "correlation_s": tau,
            "indicator_s": indicator,
            "inner_mae": first[m].mean(),
            "outer_mae": final[m].mean(),
            "using_inner_mae": corrected[m].mean(),
            "improvement": (final[m] - corrected[m]).mean(),
        }


def main(path):
    data = Windows(*load(path))
    ev = Returns.read(data)
    fly = data.ids[ev.record]
    found, left, right = outer_times(data, ev, 20)
    good = found & (pair_quality(data, ev, left, right) > 0.125)
    subset = np.asarray(list(comparisons(ev, good)))
    expected = select("return_nested_events")
    np.testing.assert_array_equal(ev.start[subset], column(expected, "start"))
    np.testing.assert_array_equal(ev.record[subset] + 1, column(expected, "record"))
    np.testing.assert_allclose(right[subset], column(expected, "outer_end"), atol=1e-7, rtol=0)
    # Baseline without filtering. Additional controls include the known smoother
    # and a first-order calcium response on a perfect, gain-scaled ball signal.
    zero = np.zeros(len(fly))
    rows = []
    for tau in (0.2, 0.5, 1, 2, 3, 5, 10, 30, 100, np.inf):
        rows.extend(predict(ev, fly, left, right, subset, tau, "none", zero, zero))
    for indicator, x, y in filter_predictions(data, ev, left, right):
        if indicator in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
            for tau in (0.2, 1, 2, 10, np.inf):
                rows.extend(predict(ev, fly, left, right, subset, tau, indicator, x, y))
    save("return_temporal_null.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1])
