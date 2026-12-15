#pragma once

// Minimal float32 sparse ADMM solver for AccelMPC.
// Uses pre-factored banded Cholesky tables (L_banded, LT_banded) and full sparse
// constraint matrices (A_full, A_full_T) in CSR format.

#include <algorithm>
#include <array>
#include <cstddef>

#include <mtl/mat/compressed2D.hpp>

#include "accelmpc/banded_chol.hpp"
#include "accelmpc/banded_trisolve.hpp"
#include "accelmpc/config.hpp"

namespace accelmpc {

namespace detail {

// CSR sparse matrix-vector product: y = A * x (no dynamic allocation).
inline void csr_matvec(const mtl::mat::compressed2D<float>& A,
                       const float* x,
                       float* y) {
    const auto& starts = A.ref_major();
    const auto& indices = A.ref_minor();
    const auto& data = A.ref_data();
    const std::size_t nrows = A.num_rows();
    for (std::size_t r = 0; r < nrows; ++r) {
        float acc = 0.0f;
        for (std::size_t p = starts[r]; p < starts[r + 1]; ++p)
            acc += data[p] * x[indices[p]];
        y[r] = acc;
    }
}

} // namespace detail

template <typename Cfg = MpcConfig<>>
class AdmmSolver {
public:
    static constexpr std::size_t n_var = Cfg::n_var;
    static constexpr std::size_t n_eq = Cfg::n_eq;
    static constexpr std::size_t n_constr = Cfg::n_constr;

    AdmmSolver(const MpcModel<Cfg>& model, const OfflineCache<Cfg>& cache)
        : cache_(cache),
          rho_eq_(static_cast<float>(model.rho_eq)),
          rho_ineq_(static_cast<float>(model.rho_ineq)) {
        for (std::size_t i = 0; i < Cfg::nx; ++i)
            q_diag_[i] = static_cast<float>(model.q_diag[i]);
        for (std::size_t j = 0; j < Cfg::nu; ++j)
            r_diag_[j] = static_cast<float>(model.r_diag[j]);

        // Set default box bounds for inequality rows:
        // H*M input bounds followed by 2*H state x/y bounds.
        for (std::size_t i = 0; i < n_constr; ++i) {
            lb_[i] = -1e6f;
            ub_[i] = 1e6f;
        }
        // Equality rows (dynamics for k=1..H) have lb = ub = 0.
        for (std::size_t i = Cfg::nx; i < n_eq; ++i) {
            lb_[i] = 0.0f;
            ub_[i] = 0.0f;
        }
    }

    void set_input_bounds(const std::array<float, Cfg::nu>& u_min,
                          const std::array<float, Cfg::nu>& u_max) {
        std::size_t row = n_eq;
        for (std::size_t k = 0; k < Cfg::horizon; ++k) {
            for (std::size_t j = 0; j < Cfg::nu; ++j) {
                lb_[row + j] = u_min[j];
                ub_[row + j] = u_max[j];
            }
            row += Cfg::nu;
        }
    }

    void set_xy_bounds(float xy_min, float xy_max) {
        std::size_t row = n_eq + Cfg::horizon * Cfg::nu;
        for (std::size_t k = 1; k <= Cfg::horizon; ++k) {
            lb_[row] = xy_min;
            ub_[row] = xy_max;
            ++row;
            lb_[row] = xy_min;
            ub_[row] = xy_max;
            ++row;
        }
    }

    void reset() {
        primal_.fill(0.0f);
        z_.fill(0.0f);
        dual_.fill(0.0f);
    }

    // Run `max_iters` ADMM iterations for initial state `x0` and constant reference `(x_ref, u_ref)`.
    void solve(const std::array<float, Cfg::nx>& x0,
               const std::array<float, Cfg::nx>& x_ref,
               const std::array<float, Cfg::nu>& u_ref,
               std::size_t max_iters = 20) {
        // Initial condition equality rows: x_0 = x0
        for (std::size_t i = 0; i < Cfg::nx; ++i) {
            lb_[i] = x0[i];
            ub_[i] = x0[i];
        }

        // Linear cost vector q = -Q * x_ref, -R * u_ref
        for (std::size_t k = 0; k <= Cfg::horizon; ++k) {
            const std::size_t base = k * Cfg::stage_size;
            for (std::size_t i = 0; i < Cfg::nx; ++i)
                q_[base + i] = -q_diag_[i] * x_ref[i];
            if (k < Cfg::horizon) {
                for (std::size_t j = 0; j < Cfg::nu; ++j)
                    q_[base + Cfg::nx + j] = -r_diag_[j] * u_ref[j];
            }
        }

        for (std::size_t iter = 0; iter < max_iters; ++iter) {
            // 1. Form weighted residual w_i = rho_i * (z_i - dual_i)
            for (std::size_t i = 0; i < n_eq; ++i)
                w_[i] = rho_eq_ * (z_[i] - dual_[i]);
            for (std::size_t i = n_eq; i < n_constr; ++i)
                w_[i] = rho_ineq_ * (z_[i] - dual_[i]);

            // 2. Sparse matvec: rhs = A_full^T * w - q
            detail::csr_matvec(cache_.A_full_T, w_.data(), rhs_.data());
            for (std::size_t i = 0; i < n_var; ++i)
                rhs_[i] -= q_[i];

            // 3. Banded Cholesky solve: (L L^T) * primal = rhs
            banded_cholesky_solve(cache_.L_banded, cache_.LT_banded, cache_.bandwidth,
                                  rhs_.data(), scratch_.data(), primal_.data(), n_var);

            // 4. Sparse matvec: Ax = A_full * primal
            detail::csr_matvec(cache_.A_full, primal_.data(), ax_.data());

            // 5. Consensus projection & dual update:
            //    z = clip(Ax + dual, lb, ub)
            //    dual = dual + Ax - z
            for (std::size_t i = 0; i < n_constr; ++i) {
                const float v = ax_[i] + dual_[i];
                const float zi = std::clamp(v, lb_[i], ub_[i]);
                z_[i] = zi;
                dual_[i] = v - zi;
            }
        }
    }

    // Extract first control action u_0 from primal vector [x_0, u_0, x_1, u_1, ...].
    std::array<float, Cfg::nu> first_control() const {
        std::array<float, Cfg::nu> u0{};
        for (std::size_t j = 0; j < Cfg::nu; ++j)
            u0[j] = primal_[Cfg::nx + j];
        return u0;
    }

    const std::array<float, n_var>& primal() const { return primal_; }
    const std::array<float, n_constr>& z() const { return z_; }
    const std::array<float, n_constr>& ax() const { return ax_; }

private:
    const OfflineCache<Cfg>& cache_;
    float rho_eq_;
    float rho_ineq_;
    std::array<float, Cfg::nx> q_diag_{};
    std::array<float, Cfg::nu> r_diag_{};

    std::array<float, n_constr> lb_{};
    std::array<float, n_constr> ub_{};
    std::array<float, n_var> q_{};

    std::array<float, n_var> primal_{};
    std::array<float, n_constr> z_{};
    std::array<float, n_constr> dual_{};

    std::array<float, n_constr> w_{};
    std::array<float, n_var> rhs_{};
    std::array<float, n_var> scratch_{};
    std::array<float, n_constr> ax_{};
};

} // namespace accelmpc
