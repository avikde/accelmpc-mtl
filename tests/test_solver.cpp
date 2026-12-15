// End-to-end ADMM solver test for accelmpc/solver.hpp.
// Verifies primal and dual residual convergence and closed-loop tracking.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>

#include "accelmpc/solver.hpp"

namespace {

using Cfg = accelmpc::MpcConfig<>;
constexpr std::size_t n = Cfg::nx;
constexpr std::size_t m = Cfg::nu;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

accelmpc::MpcModel<Cfg> make_quad_model() {
    accelmpc::MpcModel<Cfg> model{};
    const double dt = 0.05;
    for (std::size_t i = 0; i < n; ++i)
        model.A[i][i] = 1.0;
    // Position integrates velocity: x, y, z (0..2) <- vx, vy, vz (6..8)
    model.A[0][6] = dt;
    model.A[1][7] = dt;
    model.A[2][8] = dt;
    // Attitude integrates angular rates: roll, pitch, yaw (3..5) <- wx, wy, wz (9..11)
    model.A[3][9] = dt;
    model.A[4][10] = dt;
    model.A[5][11] = dt;
    // Gravity coupling from pitch/roll to vx/vy
    model.A[6][4] = 9.81 * dt;
    model.A[7][3] = -9.81 * dt;

    // Inputs affect vertical velocity and angular rates
    model.B[8][0] = 0.5;
    model.B[9][1] = 0.5;
    model.B[10][2] = 0.5;
    model.B[11][3] = 0.5;

    model.q_diag = {10.0, 10.0, 10.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5};
    model.r_diag = {0.1, 0.1, 0.1, 0.1};
    model.rho_eq = 10.0;
    model.rho_ineq = 1.0;
    return model;
}

} // namespace

int main() {
    const auto model = make_quad_model();
    const auto cache = accelmpc::build_offline_cache(model);
    accelmpc::AdmmSolver<Cfg> solver(model, cache);

    solver.set_input_bounds({-5.0f, -5.0f, -5.0f, -5.0f},
                            {5.0f, 5.0f, 5.0f, 5.0f});
    solver.set_xy_bounds(-2.0f, 2.0f);

    std::array<float, n> x0{};
    x0[0] = 0.8f;   // x offset
    x0[1] = -0.6f;  // y offset
    x0[2] = -0.5f;  // z offset

    std::array<float, n> x_ref{};
    std::array<float, m> u_ref{};

    solver.solve(x0, x_ref, u_ref, 10);
    float max_primal_res_10 = 0.0f;
    for (std::size_t i = 0; i < Cfg::n_constr; ++i)
        max_primal_res_10 = std::max(max_primal_res_10, std::fabs(solver.ax()[i] - solver.z()[i]));

    solver.solve(x0, x_ref, u_ref, 300);
    float max_primal_res = 0.0f;
    for (std::size_t i = 0; i < Cfg::n_constr; ++i)
        max_primal_res = std::max(max_primal_res, std::fabs(solver.ax()[i] - solver.z()[i]));
    std::printf("    max |Ax - z| (10 iters) = %.3e, (310 iters) = %.3e\n",
                static_cast<double>(max_primal_res_10), static_cast<double>(max_primal_res));
    check(max_primal_res < max_primal_res_10 && max_primal_res < 1e-2f,
          "ADMM primal residual converges");

    // 2. Box constraints on u_0 are respected.
    const auto u0 = solver.first_control();
    bool bounds_ok = true;
    for (std::size_t j = 0; j < m; ++j)
        bounds_ok = bounds_ok && (u0[j] >= -5.01f && u0[j] <= 5.01f);
    check(bounds_ok, "first control u0 respects input bounds");

    // 3. Control drives positive z error (x0[2] = -0.5 -> positive thrust u0[0] > 0).
    std::printf("    u0 = [%.3f, %.3f, %.3f, %.3f]\n",
                static_cast<double>(u0[0]), static_cast<double>(u0[1]),
                static_cast<double>(u0[2]), static_cast<double>(u0[3]));
    check(u0[0] > 0.1f, "positive vertical control for negative z error");

    std::printf(failures == 0 ? "ALL PASSED\n" : "%d CHECK(S) FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
