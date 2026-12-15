#pragma once

// Minimal float32 sparse ADMM solver for AccelMPC.
// Notation matches ADMM_FPGA / AccelMPC paper:
//   z   (n_var)    : primal decision trajectory [x_0, u_0, ..., x_{nh}]
//   w   (n_constr) : auxiliary consensus variable (clipped to [lb, ub])
//   y   (n_constr) : scaled dual variable
//   M_full, MT_full: full sparse constraint matrix M and its transpose M^T

#include <algorithm>
#include <array>
#include <cstddef>

#include <mtl/mat/compressed2D.hpp>

#include "accelmpc/banded_chol.hpp"
#include "accelmpc/banded_trisolve.hpp"
#include "accelmpc/config.hpp"

namespace accelmpc {

namespace detail {

// CSR sparse matrix-vector product: out = M * in (no dynamic allocation).
inline void csr_matvec(const mtl::mat::compressed2D<float>& M,
                       const float* in,
                       float* out) {
    const auto& starts = M.ref_major();
    const auto& indices = M.ref_minor();
    const auto& data = M.ref_data();
    const std::size_t nrows = M.num_rows();
    for (std::size_t r = 0; r < nrows; ++r) {
        float acc = 0.0f;
        for (std::size_t p = starts[r]; p < starts[r + 1]; ++p)
            acc += data[p] * in[indices[p]];
        out[r] = acc;
    }
}

} // namespace detail

template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
class AdmmSolver {
public:
    using Cfg = MpcConfig<nh, nx, nu>;
    static constexpr std::size_t n_var = Cfg::n_var;
    static constexpr std::size_t n_eq = Cfg::n_eq;
    static constexpr std::size_t n_constr = Cfg::n_constr;

    AdmmSolver(const MpcModel<nh, nx, nu>& model, const OfflineCache<nh, nx, nu>& cache)
        : cache_(cache),
          rho_eq_(static_cast<float>(model.rho_eq)),
          rho_ineq_(static_cast<float>(model.rho_ineq)) {
        for (std::size_t i = 0; i < nx; ++i)
            q_diag_[i] = static_cast<float>(model.q_diag[i]);
        for (std::size_t j = 0; j < nu; ++j)
            r_diag_[j] = static_cast<float>(model.r_diag[j]);

        // Default box bounds for inequality rows:
        // nh*nu input bounds followed by 2*nh state x/y bounds.
        for (std::size_t i = 0; i < n_constr; ++i) {
            lb_[i] = -1e6f;
            ub_[i] = 1e6f;
        }
        // Equality rows (dynamics for k=1..nh) have lb = ub = 0.
        for (std::size_t i = nx; i < n_eq; ++i) {
            lb_[i] = 0.0f;
            ub_[i] = 0.0f;
        }
    }

    void set_input_bounds(const std::array<float, nu>& u_min,
                          const std::array<float, nu>& u_max) {
        std::size_t row = n_eq;
        for (std::size_t k = 0; k < nh; ++k) {
            for (std::size_t j = 0; j < nu; ++j) {
                lb_[row + j] = u_min[j];
                ub_[row + j] = u_max[j];
            }
            row += nu;
        }
    }

    void set_xy_bounds(float xy_min, float xy_max) {
        std::size_t row = n_eq + nh * nu;
        for (std::size_t k = 1; k <= nh; ++k) {
            lb_[row] = xy_min;
            ub_[row] = xy_max;
            ++row;
            lb_[row] = xy_min;
            ub_[row] = xy_max;
            ++row;
        }
    }

    void reset() {
        z_.fill(0.0f);
        w_.fill(0.0f);
        y_.fill(0.0f);
    }

    // Run `max_iters` ADMM iterations for initial state `x0` and constant reference `(x_ref, u_ref)`.
    void solve(const std::array<float, nx>& x0,
               const std::array<float, nx>& x_ref,
               const std::array<float, nu>& u_ref,
               std::size_t max_iters = 20) {
        // Initial condition equality rows: x_0 = x0
        for (std::size_t i = 0; i < nx; ++i) {
            lb_[i] = x0[i];
            ub_[i] = x0[i];
        }

        // Linear cost vector q = -Q * x_ref, -R * u_ref
        for (std::size_t k = 0; k <= nh; ++k) {
            const std::size_t base = k * Cfg::stage_size;
            for (std::size_t i = 0; i < nx; ++i)
                q_[base + i] = -q_diag_[i] * x_ref[i];
            if (k < nh) {
                for (std::size_t j = 0; j < nu; ++j)
                    q_[base + nx + j] = -r_diag_[j] * u_ref[j];
            }
        }

        for (std::size_t iter = 0; iter < max_iters; ++iter) {
            // 1. Form weighted vector v_i = rho_i * (w_i - y_i)
            for (std::size_t i = 0; i < n_eq; ++i)
                v_[i] = rho_eq_ * (w_[i] - y_[i]);
            for (std::size_t i = n_eq; i < n_constr; ++i)
                v_[i] = rho_ineq_ * (w_[i] - y_[i]);

            // 2. Sparse matvec: rhs = MT_full * v - q
            detail::csr_matvec(cache_.MT_full, v_.data(), rhs_.data());
            for (std::size_t i = 0; i < n_var; ++i)
                rhs_[i] -= q_[i];

            // 3. Banded Cholesky solve: (L L^T) * z = rhs
            banded_cholesky_solve(cache_.L_banded, cache_.LT_banded, cache_.bandwidth,
                                  rhs_.data(), scratch_.data(), z_.data(), n_var);

            // 4. Sparse matvec: Mz = M_full * z
            detail::csr_matvec(cache_.M_full, z_.data(), mz_.data());

            // 5. Consensus projection & dual update:
            //    w = clip(Mz + y, lb, ub)
            //    y = y + Mz - w
            for (std::size_t i = 0; i < n_constr; ++i) {
                const float u = mz_[i] + y_[i];
                const float wi = std::clamp(u, lb_[i], ub_[i]);
                w_[i] = wi;
                y_[i] = u - wi;
            }
        }
    }

    // Extract first control action u_0 from primal vector z = [x_0, u_0, x_1, u_1, ...].
    std::array<float, nu> first_control() const {
        std::array<float, nu> u0{};
        for (std::size_t j = 0; j < nu; ++j)
            u0[j] = z_[nx + j];
        return u0;
    }

    const std::array<float, n_var>& z() const { return z_; }
    const std::array<float, n_constr>& w() const { return w_; }
    const std::array<float, n_constr>& mz() const { return mz_; }

private:
    const OfflineCache<nh, nx, nu>& cache_;
    float rho_eq_;
    float rho_ineq_;
    std::array<float, nx> q_diag_{};
    std::array<float, nu> r_diag_{};

    std::array<float, n_constr> lb_{};
    std::array<float, n_constr> ub_{};
    std::array<float, n_var> q_{};

    std::array<float, n_var> z_{};
    std::array<float, n_constr> w_{};
    std::array<float, n_constr> y_{};

    std::array<float, n_constr> v_{};
    std::array<float, n_var> rhs_{};
    std::array<float, n_var> scratch_{};
    std::array<float, n_constr> mz_{};
};

} // namespace accelmpc
