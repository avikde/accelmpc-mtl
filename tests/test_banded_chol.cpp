// Step 2 checks for accelmpc/banded_chol.hpp. Plain main(), no test framework.
// Exit code is 0 when every check passes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "accelmpc/banded_chol.hpp"

namespace {

using Cfg = accelmpc::MpcConfig<>;
constexpr std::size_t n = Cfg::nx;
constexpr std::size_t m = Cfg::nu;
constexpr std::size_t nv = Cfg::n_var;
constexpr std::size_t s = Cfg::stage_size;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

accelmpc::MpcModel<Cfg> make_model() {
    accelmpc::MpcModel<Cfg> model{};
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
            model.A[i][j] = (i == j ? 1.0 : 0.0) + 0.05 * std::sin(1.0 + 0.7 * i + 1.3 * j);
        for (std::size_t j = 0; j < m; ++j)
            model.B[i][j] = 0.1 * std::cos(0.5 * i + 0.9 * j + 0.3);
        model.q_diag[i] = 1.0 + 0.1 * i;
    }
    for (std::size_t j = 0; j < m; ++j)
        model.r_diag[j] = 0.5 + 0.1 * j;
    model.rho_eq = 8.0;
    model.rho_ineq = 4.0;
    return model;
}

} // namespace

int main() {
    const auto model = make_model();
    const auto kkt = accelmpc::assemble_kkt(model);
    const auto cache = accelmpc::build_offline_cache<double>(model);
    const std::size_t bw = cache.bandwidth;

    std::printf("n_var=%zu n_constr=%zu bandwidth=%zu\n", nv, Cfg::n_constr, bw);

    // L(i,j) for j <= i, zero outside the stored band. The diagonal is stored as
    // a reciprocal, so it is inverted here.
    auto L = [&](std::size_t i, std::size_t j) -> double {
        const std::size_t k = i - j;
        if (k == 0) return 1.0 / cache.L_banded(i, bw - 1);
        return k < bw ? cache.L_banded(i, bw - 1 - k) : 0.0;
    };

    // 1. L * L^T reproduces the KKT matrix.
    {
        double err = 0.0, scale = 1.0;
        for (std::size_t i = 0; i < nv; ++i) {
            const std::size_t j0 = i + 1 > bw ? i + 1 - bw : 0;
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = 0.0;
                for (std::size_t c = j0; c <= j; ++c)
                    sum += L(i, c) * L(j, c);
                const double ref = kkt(i, j);
                err = std::max(err, std::fabs(sum - ref));
                scale = std::max(scale, std::fabs(ref));
            }
        }
        std::printf("    max |LL^T - K| = %.3e (scale %.3e)\n", err, scale);
        check(err <= 1e-10 * scale, "L * L^T == KKT");
    }

    // 2. LT_banded is the transpose of L_banded, with matching reciprocal diagonal.
    {
        double err = 0.0;
        for (std::size_t i = 0; i < nv; ++i) {
            err = std::max(err, std::fabs(cache.LT_banded(i, 0) - cache.L_banded(i, bw - 1)));
            for (std::size_t c = 1; c < bw && i + c < nv; ++c)
                err = std::max(err, std::fabs(cache.LT_banded(i, c) - L(i + c, i)));
        }
        std::printf("    max LT mismatch = %.3e\n", err);
        check(err == 0.0, "LT_banded == L^T (with reciprocal diagonal)");
    }

    // 3. Banded forward and backward substitution solve K x = b.
    {
        std::vector<double> b(nv), y(nv), x(nv);
        for (std::size_t i = 0; i < nv; ++i)
            b[i] = std::sin(0.37 * i) + 0.1 * static_cast<double>(i % 7);

        for (std::size_t i = 0; i < nv; ++i) {
            double acc = b[i];
            for (std::size_t c = 0; c + 1 < bw; ++c)
                if (i + c + 1 >= bw)
                    acc -= cache.L_banded(i, c) * y[i + c + 1 - bw];
            y[i] = acc * cache.L_banded(i, bw - 1);
        }
        for (std::size_t ii = nv; ii-- > 0;) {
            double acc = y[ii];
            for (std::size_t c = 1; c < bw && ii + c < nv; ++c)
                acc -= cache.LT_banded(ii, c) * x[ii + c];
            x[ii] = acc * cache.LT_banded(ii, 0);
        }

        double res = 0.0, bnorm = 0.0;
        for (std::size_t i = 0; i < nv; ++i) {
            double ax = 0.0;
            for (std::size_t j = 0; j < nv; ++j)
                ax += kkt(i, j) * x[j];
            res = std::max(res, std::fabs(ax - b[i]));
            bnorm = std::max(bnorm, std::fabs(b[i]));
        }
        std::printf("    solve residual = %.3e (|b|_inf %.3e)\n", res, bnorm);
        check(res <= 1e-9 * bnorm, "banded solve gives K x = b (double)");
    }

    // 4. float cache agrees with the double cache to single precision.
    {
        const auto cache_f = accelmpc::build_offline_cache<float>(model);
        double rel = 0.0;
        for (std::size_t i = 0; i < nv; ++i)
            for (std::size_t c = 0; c < bw; ++c) {
                const double d = cache.L_banded(i, c);
                const double f = cache_f.L_banded(i, c);
                rel = std::max(rel, std::fabs(f - d) / std::max(1.0, std::fabs(d)));
            }
        std::printf("    float vs double max rel diff = %.3e\n", rel);
        check(cache_f.bandwidth == bw && rel < 1e-5, "float cache matches double cache");
    }

    // 5. Constraint matrix layout matches header_generator.py.
    {
        const auto& Af = cache.A_full;
        check(Af.num_rows() == Cfg::n_constr && Af.num_cols() == nv,
              "A_full has n_constr x n_var");

        bool init_ok = true;
        for (std::size_t i = 0; i < n; ++i)
            init_ok = init_ok && Af(i, i) == 1.0;
        check(init_ok, "initial-condition rows select x0");

        bool dyn_ok = true;
        for (std::size_t i = 0; i < n; ++i) {
            dyn_ok = dyn_ok && Af(n + i, s + i) == 1.0;
            for (std::size_t j = 0; j < n; ++j)
                dyn_ok = dyn_ok && Af(n + i, j) == -model.A[i][j];
            for (std::size_t j = 0; j < m; ++j)
                dyn_ok = dyn_ok && Af(n + i, n + j) == -model.B[i][j];
        }
        check(dyn_ok, "stage-0 dynamics rows: x1 - A x0 - B u0 = 0");

        bool box_ok = true;
        for (std::size_t j = 0; j < m; ++j)
            box_ok = box_ok && Af(Cfg::n_eq + j, n + j) == 1.0;
        const std::size_t first_xy = Cfg::n_eq + Cfg::horizon * m;
        box_ok = box_ok && Af(first_xy, s) == 1.0;
        check(box_ok, "input and x/y box rows select u_k and x_k");
    }

    std::printf(failures == 0 ? "ALL PASSED\n" : "%d CHECK(S) FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
