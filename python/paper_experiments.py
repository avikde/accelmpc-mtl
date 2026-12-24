"""Closed-loop experiments of the AccelMPC paper (arXiv:2609.09380), Figs. 6 and 7.

    uv run python python/quad_sim.py --experiment figure8
    uv run python python/quad_sim.py --experiment star

References come from trajectory_generator.py and parameters.py in
github.com/A2R-Lab/ADMM_FPGA/scripts. Items marked ASSUMPTION are not stated in the
paper or those scripts.
"""

import math
from dataclasses import dataclass

import numpy as np
import parameters as P
import trajectory_generator as tg

LENGTH = round(P.FIG8_PERIOD_S / P.TRAJ_DT)
CYCLES = tg._cycles_from_period_s(LENGTH, P.TRAJ_DT, P.FIG8_PERIOD_S)

# The entry zero-pad precedes the trajectory period in the reference (see
# _with_entry_prefix), so each experiment runs pad + period (0.56 + 25.0 =
# 25.56 s by default) and scoring is restricted to t >= PAD_S (paper_metrics.py).
PAD_S = P.TRAJ_ENTRY_ZERO_PAD * P.TRAJ_DT
DURATION_S = P.FIG8_PERIOD_S + PAD_S

# Figure-eight config of upstream evaluation/numerical_accuracy.py (footnote 3's
# 5.673 cm), which overrides ADMM_TRAJ_AMP_X/Y=1 and ADMM_XY_MIN/MAX=-1/1.
# Not P.AMP_*/P.XY_*: parameters.py defaults are the star_hold config (amp 2.0 m)
# and both experiments are built in one process, so figure8 needs its own values.
FIG8_AMP_X = FIG8_AMP_Y = 1.0
FIG8_XY_BOUNDS = (-1.0, 1.0)


def _sample(t):
    # Floor with a tolerance so t = k * TRAJ_DT maps to sample k despite float rounding.
    return math.floor(t / P.TRAJ_DT + 1e-9)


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
    loop_start: int = 0  # first sample repeated after the end, as in upstream build_traj_*_packed
    horizon: int = P.HORIZON_LENGTH
    rho_eq: float = P.RHO_EQ_PARAM
    rho_ineq: float = P.RHO_INEQ_PARAM
    q: tuple = tuple(P.Q_DIAG)
    r: tuple = tuple(P.R_DIAG)

    def _index(self, k):
        n = len(self.x_ref)
        if k < n:
            return k
        return self.loop_start + (k - n) % (n - self.loop_start)

    def reference(self, t):
        k = self._index(_sample(t))
        return self.x_ref[k].copy(), self.u_ref[k].copy()

    def window(self, t, horizon):
        """Reference over the horizon: stage k is the reference at t + k * P.TRAJ_DT, the model step."""
        k0 = _sample(t)
        idx = [self._index(k0 + k) for k in range(horizon + 1)]
        return self.x_ref[idx].copy(), self.u_ref[idx[:horizon]].copy()


def setpoint(target):
    """Hold a fixed position with the paper's weights and bounds."""
    x_ref = np.zeros((1, 12))
    x_ref[0, 0:3] = target
    return Experiment(
        x_ref=x_ref, u_ref=np.zeros((1, 4)), start=(0.0, 0.0, P.Z0),
        iters=P.ADMM_ITERATIONS, control_hz=1000.0, duration=8.0, xy_bounds=(P.XY_MIN, P.XY_MAX),
    )


def _position_only(x_ref, u_ref):
    # Match production build_traj_q_packed (xyz_cols=3): the linear cost
    # q = -Q*x_ref, -R*u_ref is nonzero only on xyz, so the non-position
    # reference states and the input feedforward are discarded. The solver's
    # quadratic Q/R are unchanged (they still regularize toward hover).
    x_ref = x_ref.copy()
    x_ref[:, 3:] = 0.0
    return x_ref, np.zeros_like(u_ref)


def _with_entry_prefix(x_ref, u_ref):
    # Upstream main() prepends TRAJ_ENTRY_ZERO_PAD zero samples to the reference and input.
    if P.TRAJ_WARMSTART_PAD != 0:
        raise ValueError("TRAJ_WARMSTART_PAD is not supported by this experiment setup")
    pad = P.TRAJ_ENTRY_ZERO_PAD
    return (
        np.vstack([np.zeros((pad, x_ref.shape[1])), x_ref]),
        np.vstack([np.zeros((pad, u_ref.shape[1])), u_ref]),
    )


def _star():
    x_ref, u_ref = tg.generate_planar_shape_rollout_trajectory(
        length=LENGTH, dt=P.TRAJ_DT, amp_x=P.AMP_X, amp_y=P.AMP_Y, z0=P.Z0, cycles=CYCLES,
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
        length=LENGTH, dt=P.TRAJ_DT, amp_x=FIG8_AMP_X, amp_y=FIG8_AMP_Y, z0=P.Z0, cycles=CYCLES,
    )
    return x_ref, u_ref, 0.0


def _build(name):
    if name == "figure8":
        # Figure-eight, H=27, K=9: the warm-started simulation in arXiv:2609.09380v2 footnote 3.
        # Amplitude 1 m and XY box [-1, 1] are upstream numerical_accuracy.py's overrides
        # (FIG8_AMP_*/FIG8_XY_BOUNDS above); control rate (1 kHz) is an ASSUMPTION.
        x_ref, u_ref, shift = _figure_eight()
        iters, control_hz, horizon, xy_bounds = 9, 1000.0, P.HORIZON_LENGTH, FIG8_XY_BOUNDS
    else:
        # Constrained star, 1 kHz, H=27, K=ADMM_ITERATIONS (docs/flight-configurations.md).
        x_ref, u_ref, shift = _star()
        iters, control_hz, horizon, xy_bounds = P.ADMM_ITERATIONS, 1000.0, P.HORIZON_LENGTH, (P.XY_MIN, P.XY_MAX)
    x_ref, u_ref = _position_only(x_ref, u_ref)
    x_ref, u_ref = _with_entry_prefix(x_ref, u_ref)
    return Experiment(
        x_ref=x_ref, u_ref=u_ref, start=tuple(x_ref[0, 0:3]), iters=iters, control_hz=control_hz,
        duration=DURATION_S, xy_bounds=xy_bounds, xy_shift=shift, loop_start=P.TRAJ_ENTRY_ZERO_PAD,
        horizon=horizon,
    )


EXPERIMENTS = {name: _build(name) for name in ("figure8", "star")}
