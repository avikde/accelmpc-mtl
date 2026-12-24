"""MPC model, motor mixing and state mapping of the AccelMPC paper (arXiv:2609.09380).

Uses crazyflie_model.py and parameters.py from github.com/A2R-Lab/ADMM_FPGA/scripts,
with the model assembly of header_generator.py.

The solver works on the 12-state [p, rp, v, omega] (rp = Gibbs vector) and on
deviations of normalized motor commands u (0..1 per rotor) from hover.
"""

import numpy as np

import parameters as P
from crazyflie_model import CrazyFlieModel

quad = CrazyFlieModel(freq=P.MODEL_FREQ)
MASS = quad.mass
U_HOVER = float(quad.hover_thrust[0])  # normalized motor command at hover

# [T, tau_x, tau_y, tau_z] = MIXER @ u, the same map as the dynamics in crazyflie_model.py.
MIXER = np.array(
    [
        [quad.kt, quad.kt, quad.kt, quad.kt],
        [-quad.el * quad.kt, -quad.el * quad.kt, quad.el * quad.kt, quad.el * quad.kt],
        [-quad.el * quad.kt, quad.el * quad.kt, quad.el * quad.kt, -quad.el * quad.kt],
        [-quad.km, quad.km, -quad.km, quad.km],
    ]
)


def mpc_matrices():
    """Discrete hover linearization with linear drag bias (header_generator.py)."""
    x_hover = np.zeros(13)
    x_hover[3] = 1.0
    A, B = quad.get_linearized_dynamics(x_hover, quad.hover_thrust)
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)
    for i, drag in ((6, P.MPC_LINEAR_DRAG_XY), (7, P.MPC_LINEAR_DRAG_XY), (8, P.MPC_LINEAR_DRAG_Z)):
        A[i, i] -= drag / MASS / P.MODEL_FREQ
    return A, B


def input_bounds():
    """Motor-command limits in deviation-from-hover form."""
    return np.full(4, P.U_ABS_MIN - U_HOVER), np.full(4, P.U_ABS_MAX - U_HOVER)


def wrench(u):
    """Normalized motor commands -> (thrust [N] along body z, body torque [N m])."""
    thrust, tau_x, tau_y, tau_z = MIXER @ np.clip(u, P.U_ABS_MIN, P.U_ABS_MAX)
    return thrust, np.array([tau_x, tau_y, tau_z])


def state_from_mujoco(data, body_id):
    """12-state [p, rp, v, omega] from a MuJoCo free body (xquat is w-first, body-to-world)."""
    return np.concatenate(
        [data.qpos[0:3], quad.qtorp(data.xquat[body_id]), data.qvel[0:3], data.qvel[3:6]]
    )
