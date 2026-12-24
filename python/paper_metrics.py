#!/usr/bin/env python3
"""Tracking metrics for a quad_sim.py .npz log, compared with AccelMPC paper Figs. 6-7.

    uv run python python/quad_sim.py --experiment star      # writes star.npz
    uv run python python/paper_metrics.py --experiment star  # reads star.npz

Position error is measured against the reference at each logged time. Feasible
samples are those whose reference lies inside the state box the controller
enforces, [xy_min - shift, xy_max - shift]. Violations follow ADMM_FPGA
evaluation/flight_metrics.py: per-axis distance outside the box, taking the max
over x and y per sample; RMS includes zero-violation samples.

Scoring is restricted to t in [PAD_S, duration) -- i.e. after the
TRAJ_ENTRY_ZERO_PAD prefix (0.56 s by default) and before the end of the
pad+period run -- matching the upstream simulation's reported window.
"""

import argparse

import numpy as np

from paper_experiments import EXPERIMENTS, PAD_S

# Reported in arXiv:2609.09380v2. "star" flight: Sec. IV-D2 (Fig. 7, 1 kHz hardware
# flight); "figure8": footnote 3 (warm-started simulation, H=27, K=9).
PAPER_FLIGHT = {
    "star": {
        "feasible_rmse_cm": 14.79,
        "feasible_frac_pct": 48.19,
        "viol_rms_cm": 0.507,
        "viol_max_cm": 3.13,
    },
}

# Upstream ADMM_FPGA simulation values (evaluation/), for direct comparison with
# this repo's MuJoCo sim over the same [PAD_S, duration) window.
PAPER_SIM = {
    "figure8": {
        "rmse_all_cm": 5.673,
    },
    "star": {
        "feasible_rmse_cm": 19.493,
        "viol_max_cm": 1.338,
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

    # Score only the post-pad window [PAD_S, duration); older logs that end at
    # FIG8_PERIOD_S are naturally truncated by the t < duration bound.
    window = (t >= PAD_S) & (t < exp.duration)
    t, pos, ref = t[window], pos[window], ref[window]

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

    flight = PAPER_FLIGHT.get(args.experiment, {})
    paper_sim = PAPER_SIM.get(args.experiment, {})
    print(f"{args.experiment}: {len(t)} samples over t in [{t[0]:.2f}, {t[-1]:.2f}] s, box [{lo:.3f}, {hi:.3f}] m")
    print(f"{'metric':<20}{'sim':>10}{'paper_flight':>14}{'paper_sim':>11}")
    for key in {**metrics, **flight, **paper_sim}:
        sim_s = f"{metrics[key]:10.3f}" if key in metrics else f"{'-':>10}"
        flight_s = f"{flight[key]:14.3f}" if key in flight else f"{'-':>14}"
        psim_s = f"{paper_sim[key]:11.3f}" if key in paper_sim else f"{'-':>11}"
        print(f"{key:<20}{sim_s}{flight_s}{psim_s}")


if __name__ == "__main__":
    main()
