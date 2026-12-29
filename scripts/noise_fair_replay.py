"""Replay all continuous ball trajectories with the published and rebalanced networks."""

import sys

import numpy as np
from connection_tuning import rebalance
from fly_comparison import replay
from noise_behavior import load
from noise_paths import output_path
from noorman_replay import replay as single_ring

from fly_heading_dynamics import Network


def main(path):
    ids, rotation, *_ = load(path)
    traces = {"ids": ids, "speed": rotation}
    for label, net in [("original", Network(1.0)), ("tuned", rebalance())]:
        traces[label] = replay(net, rotation, 10)
        print(label, flush=True)
    for n in (6, 16):
        traces[f"ring{n}"] = single_ring(n, 4, rotation, 10, 20)
    np.savez_compressed(output_path("continuous_replay.npz"), **traces)


if __name__ == "__main__":
    main(sys.argv[1])
