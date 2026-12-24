#!/usr/bin/env python3
"""Tracking metrics for a quad_sim.py .npz log, compared with AccelMPC paper Figs. 6-7.

    uv run python python/quad_sim.py --experiment star      # writes star.npz
    uv run python python/paper_metrics.py --experiment star  # reads star.npz

Position error is measured against the reference at each logged time. Feasible
samples are those whose reference lies inside the state box the controller
enforces, [xy_min - shift, xy_max - shift]. Violations follow ADMM_FPGA
evaluation/flight_metrics.py: per-axis distance outside the box, taking the max
over x and y per sample; RMS includes zero-violation samples.
"""

import argparse

import numpy as np

from paper_experiments import EXPERIMENTS

# Reported in arXiv:2609.09380v2. "star": Sec. IV-D2 (Fig. 7, 1 kHz hardware flight).
# "figure8": footnote 3 (warm-started simulation, H=27, K=9).
PAPER = {
    "figure8": {
        "rmse_all_cm": 5.673,
    },
    "star": {
        "feasible_rmse_cm": 14.79,
        "feasible_frac_pct": 48.19,
        "viol_rms_cm": 0.507,
        "viol_max_cm": 3.13,
        "sim_rmse_cm": 19.5,
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    args = parser.parse_args()

    exp = EXPERIMENTS[args.experiment]
    data = np.load(f"{args.experiment}.npz")
    t = data["t"]
    pos = data["pos"]
    ref = np.array([exp.reference(ti)[0][0:3] for ti in t])

    lo = exp.xy_bounds[0] - exp.xy_shift
    hi = exp.xy_bounds[1] - exp.xy_shift
    err = np.linalg.norm(pos - ref, axis=1)
    feasible = np.all((ref[:, :2] >= lo) & (ref[:, :2] <= hi), axis=1)
    outside = np.maximum(0.0, np.maximum(lo - pos[:, :2], pos[:, :2] - hi))
    viol = outside.max(axis=1) * 100.0

    metrics = {
        "rmse_all_cm": np.sqrt(np.mean(err**2)) * 100.0,
        "feasible_frac_pct": feasible.mean() * 100.0,
        "feasible_rmse_cm": np.sqrt(np.mean(err[feasible] ** 2)) * 100.0 if feasible.any() else float("nan"),
        "viol_rms_cm": np.sqrt(np.mean(viol**2)),
        "viol_max_cm": viol.max(),
    }

    paper = PAPER.get(args.experiment, {})
    print(f"{args.experiment}: {len(t)} samples over {t[-1]:.2f} s, box [{lo:.3f}, {hi:.3f}] m")
    print(f"{'metric':<20}{'sim':>10}{'paper':>10}")
    for key in {**metrics, **paper}:
        sim = f"{metrics[key]:10.3f}" if key in metrics else f"{'-':>10}"
        ref = f"{paper[key]:10.3f}" if key in paper else f"{'-':>10}"
        print(f"{key:<20}{sim}{ref}")


if __name__ == "__main__":
    main()
