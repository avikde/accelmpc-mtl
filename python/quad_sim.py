#!/usr/bin/env python3
"""Closed-loop MuJoCo Crazyflie 2 driven by the AccelMPC ADMM solver via ctypes.

    .venv/bin/python python/quad_sim.py --experiment fig7            # headless
    .venv/bin/python python/quad_sim.py --experiment fig6 --viewer   # interactive viewer
    .venv/bin/python python/quad_sim.py --target 1 0 1               # hold a setpoint

The MPC model, weights, bounds, and references follow the paper (paper_model.py,
paper_experiments.py). The plant is MuJoCo: it receives the normalized motor commands
through the paper's mixer, with the paper's mass.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

import paper_model as pm
from accelmpc_ctypes import NH, AccelMpc
from paper_experiments import EXPERIMENTS, Experiment, setpoint

HERE = Path(__file__).resolve().parent
XML_PATH = HERE / "models" / "bitcraze_crazyflie_2" / "scene.xml"
PLANT_TIMESTEP = 0.001


def rotation(data, body_id):
    return data.xmat[body_id].reshape(3, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=None, help="simulated seconds")
    parser.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    parser.add_argument("--csv", type=Path, default=None, help="write the trajectory to this CSV")
    parser.add_argument("--target", type=float, nargs=3, default=[1.0, 0.0, 1.0], metavar=("X", "Y", "Z"),
                        help="position setpoint when no experiment is selected")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default=None,
                        help="paper experiment (Fig. 6 or 7)")
    args = parser.parse_args()

    exp: Experiment = EXPERIMENTS[args.experiment] if args.experiment else setpoint(args.target)
    duration = args.duration or exp.duration
    if exp.horizon != NH:
        print(f"warning: paper uses H={exp.horizon}; library is built for H={NH}")

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    model.opt.timestep = PLANT_TIMESTEP
    data = mujoco.MjData(model)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
    model.body_mass[body_id] = pm.MASS
    decim = round(1.0 / (exp.control_hz * model.opt.timestep))

    A, B = pm.mpc_matrices()
    mpc = AccelMpc(A, B, list(exp.q), list(exp.r), rho_eq=exp.rho_eq, rho_ineq=exp.rho_ineq)
    mpc.set_input_bounds(*pm.input_bounds())
    mpc.set_xy_bounds(exp.xy_bounds[0] - exp.xy_shift, exp.xy_bounds[1] - exp.xy_shift)

    data.qpos[0:3] = exp.start
    mujoco.mj_forward(model, data)

    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        viewer.cam.lookat[:] = np.asarray(exp.start)
        viewer.cam.distance = 3.0
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -10

    steps = int(duration / model.opt.timestep)
    print_every = round(0.5 / model.opt.timestep)
    log = []
    u_abs = np.full(4, pm.U_HOVER)
    wrench_force = np.zeros(3)
    wrench_torque = np.zeros(3)
    x_ref = np.zeros(12)
    try:
        for k in range(steps):
            t = k * model.opt.timestep
            if k % decim == 0:
                x_ref, u_ref = exp.reference(t)
                x = pm.state_from_mujoco(data, body_id)
                u_dev = np.asarray(mpc.solve(x, x_ref, u_ref, iters=exp.iters))
                u_abs = np.clip(u_dev + pm.U_HOVER, 0.0, 1.0)
                thrust, tau = pm.wrench(u_abs)
                R = rotation(data, body_id)
                wrench_force = R @ np.array([0.0, 0.0, thrust])
                wrench_torque = R @ tau
                log.append((t, *data.qpos[0:3], *u_abs))

            # The viewer's sync() clears xfrc_applied every frame, so re-apply
            # the held wrench before each physics step.
            data.xfrc_applied[body_id, 0:3] = wrench_force
            data.xfrc_applied[body_id, 3:6] = wrench_torque
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()

            if k % print_every == 0:
                pos = data.qpos[0:3]
                err = np.linalg.norm(pos - x_ref[0:3])
                print(f"t={t:5.2f}  p=[{pos[0]: .3f} {pos[1]: .3f} {pos[2]: .3f}]  "
                      f"|e|={err:.3f}  u=[{u_abs[0]: .3f} {u_abs[1]: .3f} {u_abs[2]: .3f} {u_abs[3]: .3f}]")

            if viewer is not None and not viewer.is_running():
                break
    finally:
        if viewer is not None:
            viewer.close()
        mpc.close()

    final = np.linalg.norm(data.qpos[0:3] - x_ref[0:3])
    print(f"final position error: {final:.4f} m")

    if args.csv is not None:
        header = "t,px,py,pz,u0,u1,u2,u3"
        np.savetxt(args.csv, np.asarray(log), delimiter=",", header=header, comments="")


if __name__ == "__main__":
    main()
