"""Can a fixed nonlinear scale for the E-PG phase remove return residuals?

After noise_return_closure.py and noise_return_persistence.py:
    python scripts/noise_return_calibration.py Noorman2024.mat

Learn an increasing, piecewise linear change of angular coordinate with
one full turn per 360 degrees. No exact-return errors or nested intervals
are used for fitting. Within each fly, learn the shape on the other four
trials, with separate nuisance gains. Check large displacements and the
two exact-return measures on the fifth trial. This tests sensitivity to a
choice of coordinates. The ball supplies no direct ground truth for a
downstream decoder in darkness.
"""

import sys

import numpy as np
from noise_behavior import load, wrap
from noise_mechanisms import save
from noise_return import Windows, gain, mae
from noise_return_memory import Returns
from noise_summary import column, select
from scipy.optimize import minimize


def basis(angle, divisions):
    """Lengths along each sector, including completed turns, from the origin."""
    width = 360 / divisions
    laps, position = np.divmod(np.asarray(angle)[..., None], 360)
    return width * laps + np.clip(position - width * np.arange(divisions), 0, width)


def project(design, net):
    """Remove a trial-specific, zero-intercept gain before fitting the scale."""
    slopes = net @ design / (net @ net)
    return design - net[:, None] * slopes


def fit(projected, bound):
    # Only relative scale is identifiable. Mean derivative one fixes the units.
    size = projected.shape[1]
    gram = projected.T @ projected
    gram /= np.trace(gram)
    result = minimize(
        lambda s: 0.5 * s @ gram @ s,
        np.ones(size),
        jac=lambda s: gram @ s,
        method="SLSQP",
        bounds=[(1 / bound, bound)] * size,
        constraints={
            "type": "eq",
            "fun": lambda s: s.mean() - 1,
            "jac": lambda s: np.ones(size) / size,
        },
        options={"ftol": 1e-13, "maxiter": 500},
    )
    if not result.success:
        raise ValueError(result.message)
    assert abs(result.x.mean() - 1) < 1e-8 and result.x.min() > 0
    return result.x


def verify():
    """Recover a known nonlinear coordinate from noiseless turns of both signs."""
    rng = np.random.default_rng(1203)
    n = 16
    angles = 2 * np.pi * np.arange(n) / n
    target = 1 + 0.25 * np.cos(angles) + 0.1 * np.sin(3 * angles)
    projected = []
    for g in (0.35, 0.6, 0.85, 1):
        a = rng.uniform(-720, 720, 500)
        b = a + rng.uniform(-215, 215, len(a))
        design = basis(b, n) - basis(a, n)
        projected.append(project(design, design @ target / g))
    result = fit(np.vstack(projected), 2)
    np.testing.assert_allclose(result, target, atol=2e-5, rtol=0)
    np.testing.assert_allclose(basis(b, n).sum(-1), b, rtol=0, atol=1e-10)
    np.testing.assert_allclose((basis(b + 360, n) - basis(b, n)) @ result, 360)


def evaluate_turns(net, angle, clock):
    """Use other blocks of this trial to set the scale for held-out large turns."""
    score = np.full(len(net), np.nan)
    for fold in range(5):
        train = (clock + 40 < 2400 * fold) | (clock >= 2400 * (fold + 1) + 20)
        test = clock // 2400 == fold
        if train.any():
            score[test] = wrap(angle[test] - gain(net, angle, train) * net[test])
    assert np.isfinite(score).all()
    return score


def compare(d, ev, nested, divisions, bound):
    start = d.b[:, d.t + 2]
    # Use only reliable, large non-return displacements to learn the coordinate.
    quality = d.r[:, d.t[:, None] + 2 + np.arange(21)].min(axis=2)
    large = d.good & (quality > 0.125) & (abs(d.x) > 30)
    events = column(nested, "record").astype(int) - 1
    before = column(nested, "outer_start").astype(int)
    inner_start = column(nested, "start").astype(int)
    ex = np.full(len(ev.error), np.nan)
    inside = np.full(len(events), np.nan)
    outside = np.full(len(events), np.nan)
    rows = []
    for animal in d.animals:
        trials = np.flatnonzero(d.ids == animal)
        projected = {}
        for trial in trials:
            use = large[trial]
            a = start[trial, use]
            b = a + d.y[trial, use]
            design = basis(b, divisions) - basis(a, divisions)
            projected[trial] = project(design, d.x[trial, use])
        errors, calibrated, maps = [], [], []
        for trial in trials:
            other = [projected[k] for k in trials if k != trial]
            slopes = fit(np.vstack(other), bound)
            maps.append(slopes)

            def change(origin, step, weights=slopes):
                return (basis(origin + step, divisions) - basis(origin, divisions)) @ weights

            j = ev.record == trial
            ex[j] = wrap(change(d.b[trial, ev.start[j] + 2], ev.error[j]))
            m = events == trial
            inside[m] = wrap(change(d.b[trial, inner_start[m] + 2], column(nested, "inner")[m]))
            outside[m] = wrap(change(d.b[trial, before[m] + 2], column(nested, "outer")[m]))
            use = large[trial]
            x = d.x[trial, use]
            y = d.y[trial, use]
            clock = d.t[use]
            errors.extend(evaluate_turns(x, y, clock))
            calibrated.extend(evaluate_turns(x, change(start[trial, use], y), clock))
        j = d.ids[ev.record] == animal
        m = d.ids[events] == animal
        rows.append(
            {
                "fly": animal,
                "sectors": divisions,
                "bound": bound,
                "smallest_slope": np.min(maps),
                "largest_slope": np.max(maps),
                "large_turns": len(errors),
                "large_before": mae(np.asarray(errors)),
                "large_after": mae(np.asarray(calibrated)),
                "returns": j.sum(),
                "return_before": mae(ev.error[j]),
                "return_after": mae(ex[j]),
                "change_at_return": mae(wrap(ex[j] - ev.error[j])),
                "nested_improvement": mae(outside[m]) - mae(wrap(outside[m] - inside[m])),
            }
        )
    for x in (ex, inside, outside):
        assert np.isfinite(x).all()
    return rows


def main(path):
    verify()
    data = Windows(*load(path))
    ev = Returns.read(data)
    nested = select("return_nested_events")
    rows = []
    for n, bound in [(16, 2), (8, 2), (32, 2), (16, 10)]:
        rows += compare(data, ev, nested, n, bound)
    save("return_calibration.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1])
