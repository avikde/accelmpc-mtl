"""Smoke test for the ctypes solver wrapper. Standard library only.

Run after building the shared library:

    .venv/bin/python python/test_ctypes.py
"""

import sys

from accelmpc_ctypes import NX, NU, AccelMpc

H = 27
DT = 0.05


def quad_model():
    A = [[0.0] * NX for _ in range(NX)]
    B = [[0.0] * NU for _ in range(NX)]
    for i in range(NX):
        A[i][i] = 1.0
    A[0][6] = DT
    A[1][7] = DT
    A[2][8] = DT
    A[3][9] = DT
    A[4][10] = DT
    A[5][11] = DT
    A[6][4] = 9.81 * DT
    A[7][3] = -9.81 * DT
    B[8][0] = 0.5
    B[9][1] = 0.5
    B[10][2] = 0.5
    B[11][3] = 0.5
    q = [10, 10, 10, 5, 5, 5, 1, 1, 1, 0.5, 0.5, 0.5]
    r = [0.1, 0.1, 0.1, 0.1]
    return A, B, q, r


def check(ok, what):
    print(f"[{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        sys.exit(1)


def main():
    A, B, q, r = quad_model()
    with AccelMpc(H, A, B, q, r, rho_eq=10.0, rho_ineq=1.0) as mpc:
        check(mpc.solve_rate_hz == 50.0, "solve rate defaults to 50 Hz")
        mpc.solve_rate_hz = 100.0
        check(mpc.solve_rate_hz == 100.0, "solve rate is settable")
        mpc.solve_rate_hz = 50.0

        mpc.set_input_bounds([-5, -5, -5, -5], [5, 5, 5, 5])
        mpc.set_xy_bounds(-2.0, 2.0)

        x0 = [0.8, -0.6, -0.5] + [0.0] * (NX - 3)
        x_ref = [[0.0] * NX for _ in range(H + 1)]
        u_ref = [[0.0] * NU for _ in range(H)]

        u0_10 = mpc.solve(x0, x_ref, u_ref, iters=10)
        u0 = mpc.solve(x0, x_ref, u_ref, iters=300)

        print(f"    u0(10) = {[round(v, 4) for v in u0_10]}")
        print(f"    u0(310) = {[round(v, 4) for v in u0]}")
        check(all(-5.01 <= v <= 5.01 for v in u0), "first control respects input bounds")
        check(u0[0] > 0.1, "positive vertical control for negative z error")
        check(len(mpc.z()) == (H + 1) * NX + H * NU, "primal solution has n_var entries")

    with AccelMpc(20, A, B, q, r, rho_eq=10.0, rho_ineq=1.0) as mpc:
        check(mpc.horizon == 20, "horizon is taken from the constructor")
        u0 = mpc.solve(x0, [[0.0] * NX for _ in range(21)], [[0.0] * NU for _ in range(20)], iters=100)
        check(len(mpc.z()) == 21 * NX + 20 * NU and u0[0] > 0.1, "H=20 instance solves")

    try:
        AccelMpc(33, A, B, q, r)
        check(False, "unsupported horizon is rejected")
    except ValueError:
        check(True, "unsupported horizon is rejected")

    print("ALL PASSED")


if __name__ == "__main__":
    main()
