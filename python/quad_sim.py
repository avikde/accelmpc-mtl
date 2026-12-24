#!/usr/bin/env python3
"""Closed-loop MuJoCo quadrotor driven by the AccelMPC ADMM solver via ctypes.

    .venv/bin/python python/quad_sim.py            # headless, prints tracking
    .venv/bin/python python/quad_sim.py --viewer   # interactive MuJoCo viewer

The MPC model is a hover linearization around u_ref = [mg, 0, 0, 0], with
state x = [p(3), rpy(3), v(3), omega(3)] and input u = [T, tau_x, tau_y, tau_z].
The four rotor thrusts are recovered from u by a mixer, saturated, and turned
back into a net body wrench applied through MuJoCo's xfrc_applied.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from accelmpc_ctypes import NX, NU, AccelMpc

HERE = Path(__file__).resolve().parent
XML_PATH = HERE / "models" / "bitcraze_crazyflie_2" / "scene.xml"
G = 9.81


def rotation(data, body_id):
    return data.xmat[body_id].reshape(3, 3)


def euler_from_rot(R):
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def state_vector(data, body_id):
    R = rotation(data, body_id)
    return np.concatenate([data.qpos[0:3], euler_from_rot(R), data.qvel[0:3], data.qvel[3:6]])


def linear_model(dt, mass, inertia):
    """Hover-linearized quadrotor: p' = v, rpy' = omega, vx' = g*pitch, vy' = -g*roll."""
    A = np.eye(NX)
    B = np.zeros((NX, NU))
    A[0:3, 6:9] = np.eye(3) * dt
    A[3:6, 9:12] = np.eye(3) * dt
    A[6, 4] = G * dt   # vx <- pitch
    A[7, 3] = -G * dt  # vy <- roll
    B[8, 0] = dt / mass
    B[9, 1] = dt / inertia[0]
    B[10, 2] = dt / inertia[1]
    B[11, 3] = dt / inertia[2]
    return A, B


class RotorMixer:
    """Maps [T, tau_x, tau_y, tau_z] to saturated rotor thrusts, then back to a wrench."""

    def __init__(self, arm, kappa, f_max):
        self.arm = arm
        self.f_max = f_max
        # rows: total thrust, roll, pitch, yaw (rotor reaction)
        self.M = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [arm, arm, -arm, -arm],
                [-arm, arm, arm, -arm],
                [kappa, -kappa, kappa, -kappa],
            ]
        )

    def __call__(self, u):
        f = np.linalg.solve(self.M, np.asarray(u, dtype=float))
        f = np.clip(f, 0.0, self.f_max)
        return float(f.sum()), self.M[1:] @ f, f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=8.0, help="simulated seconds")
    parser.add_argument("--iters", type=int, default=20, help="ADMM iterations per control step")
    parser.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    parser.add_argument("--csv", type=Path, default=None, help="write the trajectory to this CSV")
    parser.add_argument("--target", type=float, nargs=3, default=[1.0, 0.0, 1.2], metavar=("X", "Y", "Z"),
                        help="position reference")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cf2")

    dt_ctrl = 0.02  # 50 Hz MPC
    decim = max(1, round(dt_ctrl / model.opt.timestep))
    mass = float(model.body_mass[body_id])
    inertia = np.asarray(model.body_inertia[body_id])
    hover_thrust = mass * G

    A, B = linear_model(dt_ctrl, mass, inertia)
    q = [10, 10, 10, 5, 5, 5, 1, 1, 1, 0.5, 0.5, 0.5]
    r = [0.1, 0.1, 0.1, 0.1]

    f_max = 0.0875  # N per rotor (Crazyflie 2: 0.35 N total thrust)
    tau_max = 0.005
    mixer = RotorMixer(arm=0.0325, kappa=0.006, f_max=f_max)

    mpc = AccelMpc(A, B, q, r, rho_eq=10.0, rho_ineq=1.0)
    mpc.set_input_bounds(
        [-hover_thrust, -tau_max, -tau_max, -tau_max],
        [4 * f_max - hover_thrust, tau_max, tau_max, tau_max],
    )
    mpc.set_xy_bounds(-2.0, 2.0)

    x_ref = np.zeros(NX)
    x_ref[0:3] = args.target
    # The linear model has no gravity term, so the MPC's first input is a thrust
    # *deviation* from hover. Add m*g back before the mixer.
    u_ref = np.zeros(NU)

    data.qpos[0:3] = [0.0, 0.0, 1.2]
    mujoco.mj_forward(model, data)

    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        start = data.qpos[0:3].copy()
        span = np.linalg.norm(x_ref[0:3] - start)
        half_width = 0.5 * span + 0.3
        viewer.cam.lookat[:] = 0.5 * (start + x_ref[0:3])
        viewer.cam.distance = half_width / (np.tan(np.radians(model.vis.global_.fovy) / 2) * 16 / 9)
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -10

    steps = int(args.duration / model.opt.timestep)
    log = []
    u = u_ref.copy()
    u_physical = np.array([hover_thrust, 0.0, 0.0, 0.0])
    wrench_force = np.zeros(3)
    wrench_torque = np.zeros(3)
    try:
        for k in range(steps):
            if k % decim == 0:
                x = state_vector(data, body_id)
                u = np.asarray(mpc.solve(x, x_ref, u_ref, iters=args.iters))
                u_physical = u.copy()
                u_physical[0] += hover_thrust
                total_thrust, tau, rotor_f = mixer(u_physical)
                R = rotation(data, body_id)
                wrench_force = R @ np.array([0.0, 0.0, total_thrust])
                wrench_torque = R @ tau
                log.append((k * model.opt.timestep, *data.qpos[0:3], *u_physical, *rotor_f))

            # The viewer's sync() clears xfrc_applied every frame, so re-apply
            # the held wrench before each physics step.
            data.xfrc_applied[body_id, 0:3] = wrench_force
            data.xfrc_applied[body_id, 3:6] = wrench_torque
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()

            if k % (decim * 50) == 0:
                pos = data.qpos[0:3]
                err = np.linalg.norm(pos - x_ref[0:3])
                print(f"t={k * model.opt.timestep:5.2f}  p=[{pos[0]: .3f} {pos[1]: .3f} {pos[2]: .3f}]  "
                      f"|e|={err:.3f}  u=[{u_physical[0]: .3f} {u_physical[1]: .3f} {u_physical[2]: .3f} {u_physical[3]: .3f}]")

            if viewer is not None and not viewer.is_running():
                break
    finally:
        if viewer is not None:
            viewer.close()
        mpc.close()

    final = np.linalg.norm(data.qpos[0:3] - x_ref[0:3])
    print(f"final position error: {final:.4f} m")

    if args.csv is not None:
        header = "t,px,py,pz,uT,taux,tauy,tauz,f0,f1,f2,f3"
        np.savetxt(args.csv, np.asarray(log), delimiter=",", header=header, comments="")


if __name__ == "__main__":
    main()
