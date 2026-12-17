// Checks for accelmpc/offline_cache.hpp and accelmpc/banded_trisolve.hpp.
// Plain main(), no test framework. Exit code is 0 when every check passes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "accelmpc/offline_cache.hpp"
#include "accelmpc/banded_trisolve.hpp"

namespace {

using Cfg = accelmpc::MpcConfig<>;
constexpr std::size_t nh = 27;
constexpr std::size_t nx = 12;
constexpr std::size_t nu = 4;
constexpr std::size_t nv = Cfg::n_var;
constexpr std::size_t s = Cfg::stage_size;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

accelmpc::MpcModel<> make_model() {
    accelmpc::MpcModel<> model{};
    for (std::size_t i = 0; i < nx; ++i) {
        for (std::size_t j = 0; j < nx; ++j)
            model.A[i][j] = (i == j ? 1.0 : 0.0) + 0.05 * std::sin(1.0 + 0.7 * i + 1.3 * j);
        for (std::size_t j = 0; j < nu; ++j)
            model.B[i][j] = 0.1 * std::cos(0.5 * i + 0.9 * j + 0.3);
        model.q_diag[i] = 1.0 + 0.1 * i;
    }
    for (std::size_t j = 0; j < nu; ++j)
        model.r_diag[j] = 0.5 + 0.1 * j;
    model.rho_eq = 8.0;
    model.rho_ineq = 4.0;
    return model;
}

} // namespace

int main() {
    const auto model = make_model();
    const auto kkt = accelmpc::assemble_kkt(model);
    const auto cache = accelmpc::build_offline_cache(model);
    const std::size_t bw = cache.bandwidth;

    std::printf("n_var=%zu n_constr=%zu bandwidth=%zu\n", nv, Cfg::n_constr, bw);

    // L(i,j) for j <= i, zero outside the stored band. The diagonal is stored as
    // a reciprocal, so it is inverted here.
    auto L = [&](std::size_t i, std::size_t j) -> double {
        const std::size_t k = i - j;
        if (k == 0) return 1.0 / static_cast<double>(cache.L_banded(i, bw - 1));
        return k < bw ? static_cast<double>(cache.L_banded(i, bw - 1 - k)) : 0.0;
    };

    // 1. L * L^T reproduces the KKT matrix within float32 precision.
    {
        double err = 0.0, scale = 1.0;
        for (std::size_t i = 0; i < nv; ++i) {
            const std::size_t j0 = i + 1 > bw ? i + 1 - bw : 0;
            for (std::size_t j = j0; j <= i; ++j) {
                double sum = 0.0;
                for (std::size_t c = j0; c <= j; ++c)
                    sum += L(i, c) * L(j, c);
                const double ref = kkt(i, j);
                err = std::max(err, std::fabs(sum - ref));
                scale = std::max(scale, std::fabs(ref));
            }
        }
        std::printf("    max |LL^T - K| = %.3e (scale %.3e)\n", err, scale);
        check(err <= 1e-5 * scale, "L * L^T == KKT (float32)");
    }

    // 2. LT_banded is the transpose of L_banded, with matching reciprocal diagonal.
    {
        float err = 0.0f;
        for (std::size_t i = 0; i < nv; ++i) {
            err = std::max(err, std::fabs(cache.LT_banded(i, 0) - cache.L_banded(i, bw - 1)));
            for (std::size_t c = 1; c < bw && i + c < nv; ++c)
                err = std::max(err, std::fabs(cache.LT_banded(i, c) - cache.L_banded(i + c, bw - 1 - c)));
        }
        std::printf("    max LT mismatch = %.3e\n", static_cast<double>(err));
        check(err == 0.0f, "LT_banded == L^T (with reciprocal diagonal)");
    }

    // 3. Banded forward and backward substitution (banded_cholesky_solve) solve K z = b.
    {
        std::vector<float> b(nv), y(nv), z(nv);
        for (std::size_t i = 0; i < nv; ++i)
            b[i] = static_cast<float>(std::sin(0.37 * i) + 0.1 * static_cast<double>(i % 7));

        accelmpc::banded_cholesky_solve(cache.L_banded, cache.LT_banded, bw,
                                        b.data(), y.data(), z.data(), nv);

        double res = 0.0, bnorm = 0.0;
        for (std::size_t i = 0; i < nv; ++i) {
            double kz = 0.0;
            for (std::size_t j = 0; j < nv; ++j)
                kz += kkt(i, j) * static_cast<double>(z[j]);
            res = std::max(res, std::fabs(kz - static_cast<double>(b[i])));
            bnorm = std::max(bnorm, std::fabs(static_cast<double>(b[i])));
        }
        std::printf("    solve residual = %.3e (|b|_inf %.3e)\n", res, bnorm);
        check(res <= 1e-4 * bnorm, "banded_cholesky_solve gives K z = b (float32)");
    }

    // 4. Constraint matrix layout M_full and transpose MT_full match header_generator.py.
    {
        const auto& Mf = cache.M_full;
        const auto& MTf = cache.MT_full;
        check(Mf.num_rows() == Cfg::n_constr && Mf.num_cols() == nv,
              "M_full has n_constr x n_var");
        check(MTf.num_rows() == nv && MTf.num_cols() == Cfg::n_constr && MTf.nnz() == Mf.nnz(),
              "MT_full has n_var x n_constr with matching nnz");

        bool init_ok = true;
        for (std::size_t i = 0; i < nx; ++i)
            init_ok = init_ok && Mf(i, i) == 1.0f;
        check(init_ok, "initial-condition rows select x0");

        bool dyn_ok = true;
        for (std::size_t i = 0; i < nx; ++i) {
            dyn_ok = dyn_ok && Mf(nx + i, s + i) == 1.0f;
            for (std::size_t j = 0; j < nx; ++j)
                dyn_ok = dyn_ok && Mf(nx + i, j) == static_cast<float>(-model.A[i][j]);
            for (std::size_t j = 0; j < nu; ++j)
                dyn_ok = dyn_ok && Mf(nx + i, nx + j) == static_cast<float>(-model.B[i][j]);
        }
        check(dyn_ok, "stage-0 dynamics rows: x1 - A x0 - B u0 = 0");

        bool box_ok = true;
        for (std::size_t j = 0; j < nu; ++j)
            box_ok = box_ok && Mf(Cfg::n_eq + j, nx + j) == 1.0f;
        const std::size_t first_xy = Cfg::n_eq + nh * nu;
        box_ok = box_ok && Mf(first_xy, s) == 1.0f;
        check(box_ok, "input and x/y box rows select u_k and x_k");
    }

    std::printf(failures == 0 ? "ALL PASSED\n" : "%d CHECK(S) FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
