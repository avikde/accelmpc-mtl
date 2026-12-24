#!/usr/bin/env python3
"""Closed-loop MuJoCo Crazyflie 2 driven by the AccelMPC ADMM solver via ctypes.

    .venv/bin/python python/quad_sim.py --experiment star            # headless
    .venv/bin/python python/quad_sim.py --experiment figure8 --viewer   # interactive viewer
    .venv/bin/python python/quad_sim.py --target 1 0 0               # hold a setpoint

The MPC model, weights, bounds, and references follow the paper (paper_model.py,
paper_experiments.py). The plant is MuJoCo: it receives the normalized motor commands
through the paper's mixer, with the paper's mass. The plant also applies the same
linear drag the MPC model assumes (parameters.MPC_LINEAR_DRAG_*): MuJoCo's passive
mesh fluid drag (~-0.04 m/s^2 at 1 m/s) is 40x-60x weaker than the MPC's
-drag/m*v (-2.5 m/s^2 per 1 m/s at m=0.048 kg), so without it the drone overshoots
where the MPC expects drag braking. MuJoCo's own fluid drag is disabled to avoid
double-counting, leaving the explicit linear drag as the only drag in the plant.
"""

import argparse
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

import paper_model as pm
import parameters as P
from accelmpc_ctypes import AccelMpc
from paper_experiments import EXPERIMENTS, Experiment, setpoint

HERE = Path(__file__).resolve().parent
XML_PATH = HERE / "models" / "bitcraze_crazyflie_2" / "scene.xml"
PLANT_TIMESTEP = 0.001


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=None, help="simulated seconds")
    parser.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    parser.add_argument("--target", type=float, nargs=3, default=[1.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                        help="position setpoint when no experiment is selected")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default=None,
                        help="paper experiment: figure8 (Fig. 6) or star (Fig. 7)")
    args = parser.parse_args()

    exp: Experiment = EXPERIMENTS.get(args.experiment) or setpoint(args.target)
    duration = args.duration or exp.duration

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    model.opt.timestep = PLANT_TIMESTEP
    # Disable MuJoCo's passive fluid drag; the plant gets the MPC's linear drag
    # explicitly in the step loop below instead (see module docstring).
    model.opt.density = 0.0
    model.opt.viscosity = 0.0
    data = mujoco.MjData(model)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
    model.body_mass[body_id] = pm.MASS
    # Recompute derived inertia quantities (body_subtreemass, ...) for the new mass;
    # without this MuJoCo keeps using the XML mass (0.027 kg) internally.
    mujoco.mj_setConst(model, data)
    drag = np.array([P.MPC_LINEAR_DRAG_XY, P.MPC_LINEAR_DRAG_XY, P.MPC_LINEAR_DRAG_Z])
    decim = round(1.0 / (exp.control_hz * model.opt.timestep))

    A, B = pm.mpc_matrices()

    data.qpos[0:3] = exp.start
    mujoco.mj_forward(model, data)

    if args.viewer:
        from mujoco import viewer as mj_viewer

        viewer_cm = mj_viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    else:
        viewer_cm = nullcontext()

    steps = int(duration / model.opt.timestep)
    log = []
    u_abs = np.full(4, pm.U_HOVER)
    wrench_force = np.zeros(3)
    wrench_torque = np.zeros(3)
    x_ref = np.zeros(12)
    with AccelMpc(exp.horizon, A, B, list(exp.q), list(exp.r), rho_eq=exp.rho_eq, rho_ineq=exp.rho_ineq,
                  solve_rate_hz=exp.control_hz) as mpc, viewer_cm as viewer:
        mpc.set_input_bounds(*pm.input_bounds())
        mpc.set_xy_bounds(exp.xy_bounds[0] - exp.xy_shift, exp.xy_bounds[1] - exp.xy_shift)

        if viewer is not None:
            viewer.cam.lookat[:] = np.asarray(exp.start)
            viewer.cam.distance = 3.0
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -10

        for k in range(steps):
            t = k * model.opt.timestep
            if k % decim == 0:
                x_traj, u_traj = exp.window(t, mpc.horizon)
                x_ref = x_traj[0]
                x = pm.state_from_mujoco(data, body_id)
                u_dev = np.asarray(mpc.solve(x, x_traj, u_traj, iters=exp.iters))
                u_abs = np.clip(u_dev + pm.U_HOVER, 0.0, 1.0)
                thrust, tau = pm.wrench(u_abs)
                R = data.xmat[body_id].reshape(3, 3)
                wrench_force = R @ np.array([0.0, 0.0, thrust])
                wrench_torque = R @ tau
                log.append((t, *data.qpos[0:3], *u_abs))

            # The viewer's sync() clears xfrc_applied every frame, so re-apply
            # the held wrench before each physics step. Add the linear drag the
            # MPC model assumes, F = -drag * v (world frame, like xfrc_applied;
            # qvel[0:3] of the free joint is the world linear velocity).
            drag_force = -drag * data.qvel[0:3]
            data.xfrc_applied[body_id, 0:3] = wrench_force + drag_force
            data.xfrc_applied[body_id, 3:6] = wrench_torque
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()

            if viewer is not None and not viewer.is_running():
                break

    final = np.linalg.norm(data.qpos[0:3] - x_ref[0:3])
    print(f"final position error: {final:.4f} m")

    if args.experiment is not None:
        log = np.asarray(log)
        np.savez(f"{args.experiment}.npz", t=log[:, 0], pos=log[:, 1:4], u=log[:, 4:8])


if __name__ == "__main__":
    main()
