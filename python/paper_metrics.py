#!/usr/bin/env python3
"""Tracking metrics for a quad_sim.py CSV log, compared with AccelMPC paper Figs. 6-7.

    uv run python python/quad_sim.py --experiment fig7 --csv build/fig7.csv
    uv run python python/paper_metrics.py build/fig7.csv --experiment fig7

Position error is measured against the reference at each logged time. Feasible
samples are those whose reference lies inside the state box the controller
enforces, [xy_min - shift, xy_max - shift]. Violations follow ADMM_FPGA
evaluation/flight_metrics.py: per-axis distance outside the box, taking the max
over x and y per sample; RMS includes zero-violation samples.
"""

import argparse
from pathlib import Path

import numpy as np

from paper_experiments import EXPERIMENTS

# Reported in arXiv:2609.09380v2, Sec. IV-D2 (Fig. 7 is the 1 kHz hardware flight).
PAPER = {
    "fig7": {
        "feasible_rmse_cm": 14.79,
        "feasible_frac_pct": 48.19,
        "viol_rms_cm": 0.507,
        "viol_max_cm": 3.13,
        "sim_rmse_cm": 19.5,
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    args = parser.parse_args()

    exp = EXPERIMENTS[args.experiment]
    data = np.loadtxt(args.csv, delimiter=",", skiprows=1)
    t = data[:, 0]
    pos = data[:, 1:4]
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
    for key, value in metrics.items():
        ref_value = paper.get(key)
        ref_text = f"{ref_value:10.3f}" if ref_value is not None else f"{'-':>10}"
        print(f"{key:<20}{value:10.3f}{ref_text}")
    if "sim_rmse_cm" in paper:
        print(f"{'paper sim RMSE (float)':<20}{'':>10}{paper['sim_rmse_cm']:10.3f}")


if __name__ == "__main__":
    main()
