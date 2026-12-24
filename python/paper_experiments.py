"""Closed-loop experiments of the AccelMPC paper (arXiv:2609.09380), Figs. 6 and 7.

    uv run python python/quad_sim.py --experiment fig6
    uv run python python/quad_sim.py --experiment fig7

References come from trajectory_generator.py and parameters.py in
github.com/A2R-Lab/ADMM_FPGA/scripts. Items marked ASSUMPTION are not stated in the
paper or those scripts.
"""

from dataclasses import dataclass

import numpy as np

import parameters as P
import trajectory_generator as tg

HOVER_ALTITUDE = 1.2  # quad_sim start height (ASSUMPTION for the paper's z0 = 0)
LENGTH = round(P.FIG8_PERIOD_S / P.TRAJ_DT)
CYCLES = tg._cycles_from_period_s(LENGTH, P.TRAJ_DT, P.FIG8_PERIOD_S)


@dataclass(frozen=True)
class Experiment:
    x_ref: np.ndarray  # (samples, 12), sampled every P.TRAJ_DT, looped
    u_ref: np.ndarray  # (samples, 4), deviation from hover
    start: tuple
    iters: int
    control_hz: float  # solve rate of the control loop
    duration: float
    xy_bounds: tuple
    xy_shift: float = 0.0
    horizon: int = P.HORIZON_LENGTH
    rho_eq: float = P.RHO_EQ_PARAM
    rho_ineq: float = P.RHO_INEQ_PARAM
    q: tuple = tuple(P.Q_DIAG)
    r: tuple = tuple(P.R_DIAG)

    def reference(self, t):
        k = int(t / P.TRAJ_DT) % len(self.x_ref)
        return self.x_ref[k].copy(), self.u_ref[k].copy()

    def window(self, t, horizon):
        """Reference over the horizon: stage k is the reference at t + k * P.TRAJ_DT, the model step."""
        k0 = int(t / P.TRAJ_DT)
        idx = [(k0 + k) % len(self.x_ref) for k in range(horizon + 1)]
        return self.x_ref[idx].copy(), self.u_ref[idx[:horizon]].copy()


def setpoint(target):
    """Hold a fixed position with the paper's weights and bounds."""
    x_ref = np.zeros((1, 12))
    x_ref[0, 0:3] = target
    return Experiment(
        x_ref=x_ref, u_ref=np.zeros((1, 4)), start=(0.0, 0.0, HOVER_ALTITUDE),
        iters=P.ADMM_ITERATIONS, control_hz=1000.0, duration=8.0, xy_bounds=(P.XY_MIN, P.XY_MAX),
    )


def _star():
    x_ref, u_ref = tg.generate_planar_shape_rollout_trajectory(
        length=LENGTH, dt=P.TRAJ_DT, amp_x=P.AMP_X, amp_y=P.AMP_Y, z0=HOVER_ALTITUDE, cycles=CYCLES,
        shape="star_hold", square_sharpness=P.SQUARE_SHARPNESS, star_points=P.STAR_POINTS,
        star_inner_ratio=P.STAR_INNER_RATIO, star_inner_hold=P.STAR_INNER_HOLD,
        rose_petals=P.ROSE_PETALS, rose_mod=P.ROSE_MOD, chicane_mix=P.CHICANE_MIX,
        hubstar_vertices=P.HUBSTAR_VERTICES,
    )
    # Same static-box shift as header_generator.py for star_hold.
    shift = P.AMP_X * P.STAR_INNER_RATIO * np.cos(np.arctan2(P.AMP_X, P.AMP_Y))
    return x_ref, u_ref, shift


def _figure_eight():
    x_ref, u_ref = tg.generate_figure8_rollout_trajectory(
        length=LENGTH, dt=P.TRAJ_DT, amp_x=P.AMP_X, amp_y=P.AMP_Y, z0=HOVER_ALTITUDE, cycles=CYCLES,
    )
    return x_ref, u_ref, 0.0


def _build(name):
    if name == "fig6":
        # Paper: 500 Hz, H=20, K=28, unconstrained. The XY box is ASSUMPTION (widened).
        x_ref, u_ref, shift = _figure_eight()
        return Experiment(
            x_ref=x_ref, u_ref=u_ref, start=tuple(x_ref[0, 0:3]), iters=28, control_hz=500.0,
            duration=P.FIG8_PERIOD_S, xy_bounds=(-10.0, 10.0), xy_shift=shift, horizon=20,
        )
    # fig7: 1 kHz, H=27, K=9, static XY box, star reference.
    x_ref, u_ref, shift = _star()
    return Experiment(
        x_ref=x_ref, u_ref=u_ref, start=tuple(x_ref[0, 0:3]), iters=9, control_hz=1000.0,
        duration=P.FIG8_PERIOD_S, xy_bounds=(P.XY_MIN, P.XY_MAX), xy_shift=shift,
    )


EXPERIMENTS = {name: _build(name) for name in ("fig6", "fig7")}
