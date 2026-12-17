#pragma once

// Offline builder: assembles the stacked constraint matrix M_full and ADMM KKT
// matrix (K = P + M^T Sigma M) from the linearized model (A, B, Q, R), factors
// the KKT with MTL5 sparse Cholesky (natural order), and extracts L and L^T
// into float32 banded tables.
//
// Banded layout (row i of L holds columns i-bw+1 .. i):
//   L_banded(i, bw-1-k)  = L(i, i-k),  k = 0..bw-1, so column bw-1 is the diagonal
//   LT_banded(i, k)      = L(i+k, i),  k = 0..bw-1, so column 0 is the diagonal
// The diagonal entries store reciprocals 1 / L(i,i), so the solves multiply.

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/inserter.hpp>
#include <mtl/operation/spgemm.hpp>
#include <mtl/sparse/factorization/sparse_cholesky.hpp>

#include "accelmpc/config.hpp"

namespace accelmpc {

template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
struct MpcModel {
    std::array<std::array<double, nx>, nx> A{};
    std::array<std::array<double, nu>, nx> B{};
    std::array<double, nx> q_diag{};
    std::array<double, nu> r_diag{};
    double rho_eq = 1.0;
    double rho_ineq = 1.0;
};

template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
struct OfflineCache {
    std::size_t bandwidth;
    mtl::mat::dense2D<float> L_banded;      // n_var x bandwidth
    mtl::mat::dense2D<float> LT_banded;     // n_var x bandwidth
    mtl::mat::compressed2D<float> M_full;   // n_constr x n_var (stacked constraint matrix M)
    mtl::mat::compressed2D<float> MT_full;  // n_var x n_constr (M^T)
};

// Builds stacked constraint matrix M = [M_eq; M_ineq].
// Rows: [initial condition; dynamics; input box (per stage); x/y box (k=1..nh)].
template <typename Scalar = float, std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
mtl::mat::compressed2D<Scalar> assemble_constraints(const MpcModel<nh, nx, nu>& model) {
    using Cfg = MpcConfig<nh, nx, nu>;
    constexpr std::size_t s = Cfg::stage_size;

    mtl::mat::compressed2D<Scalar> M(Cfg::n_constr, Cfg::n_var);
    {
        // inserter(Matrix& matrix, size_type estimated_nnz_per_row = 25);
        mtl::mat::inserter<mtl::mat::compressed2D<Scalar>, mtl::mat::update_plus<Scalar>> ins(M, s + 1);

        // Initial condition x_0 = x_init.
        for (std::size_t i = 0; i < nx; ++i) {
            // `ins[row][col]` uses the matrix row and column indices
            ins[i][i] << Scalar(1);
            // `update_plus` makes repeated inserts to the same (r, c) add together
        }

        // Dynamics x_{k+1} - A x_k - B u_k = 0.
        for (std::size_t k = 0; k < nh; ++k) {
            const std::size_t r0 = (k + 1) * nx;
            const std::size_t xk = k * s;
            const std::size_t uk = xk + nx;
            const std::size_t xk1 = xk + s;
            for (std::size_t i = 0; i < nx; ++i) {
                ins[r0 + i][xk1 + i] << Scalar(1);
                for (std::size_t j = 0; j < nx; ++j)
                    if (model.A[i][j] != 0.0)
                        ins[r0 + i][xk + j] << static_cast<Scalar>(-model.A[i][j]);
                for (std::size_t j = 0; j < nu; ++j)
                    if (model.B[i][j] != 0.0)
                        ins[r0 + i][uk + j] << static_cast<Scalar>(-model.B[i][j]);
            }
        }

        // Input box rows and state (x, y) box rows.
        std::size_t row = Cfg::n_eq;
        for (std::size_t k = 0; k < nh; ++k) {
            const std::size_t uk = k * s + nx;
            for (std::size_t j = 0; j < nu; ++j)
                ins[row + j][uk + j] << Scalar(1);
            row += nu;
        }
        for (std::size_t k = 1; k <= nh; ++k) {
            const std::size_t xk = k * s;
            ins[row++][xk] << Scalar(1);
            ins[row++][xk + 1] << Scalar(1);
        }
    }
    return M;
}

// Interleaved variable layout [x_0, u_0, x_1, u_1, ..., x_{nh}], stage_size = nx + nu.
// KKT = P + M^T Sigma M = P + rho_eq * M_eq^T M_eq + rho_ineq * M_ineq^T M_ineq.
template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
mtl::mat::compressed2D<double> assemble_kkt(const MpcModel<nh, nx, nu>& model) {
    using Cfg = MpcConfig<nh, nx, nu>;
    constexpr std::size_t s = Cfg::stage_size;

    const auto M = assemble_constraints<double>(model);
    const auto m_csc = mtl::sparse::util::crs_to_csc(M);
    const mtl::mat::compressed2D<double> MT(
        m_csc.ncols, m_csc.nrows, m_csc.nnz(),
        m_csc.col_ptr.data(), m_csc.row_ind.data(), m_csc.values.data());

    // Form Sigma * M by scaling equality rows by rho_eq and inequality rows by rho_ineq.
    // Diagonal multiply heuristic (not delegate to spGEMM)
    auto SigmaM = M;
    const auto& starts = SigmaM.ref_major();
    auto& data = SigmaM.ref_data();
    for (std::size_t r = 0; r < Cfg::n_constr; ++r) {
        const double rho = (r < Cfg::n_eq) ? model.rho_eq : model.rho_ineq;
        for (std::size_t p = starts[r]; p < starts[r + 1]; ++p)
            data[p] *= rho;
    }

    // M^T * (Sigma * M) via MTL5 Gustavson SpGEMM
    // Note that SpGEMM in MTL5 does not support a sum
    const auto MTSigmaM = mtl::spgemm(MT, SigmaM);

    // add diagonal cost P by constructing a new sparse matrix with an inserter
    mtl::mat::compressed2D<double> K(Cfg::n_var, Cfg::n_var);
    {
        mtl::mat::inserter<mtl::mat::compressed2D<double>, mtl::mat::update_plus<double>> ins(K, 3 * s);
        const auto& k_starts = MTSigmaM.ref_major();
        const auto& k_idx = MTSigmaM.ref_minor();
        const auto& k_data = MTSigmaM.ref_data();
        for (std::size_t r = 0; r < Cfg::n_var; ++r)
            for (std::size_t p = k_starts[r]; p < k_starts[r + 1]; ++p)
                ins[r][k_idx[p]] << k_data[p];

        for (std::size_t k = 0; k <= nh; ++k)
            for (std::size_t i = 0; i < nx; ++i)
                ins[k * s + i][k * s + i] << model.q_diag[i];
        for (std::size_t k = 0; k < nh; ++k)
            for (std::size_t j = 0; j < nu; ++j)
                ins[k * s + nx + j][k * s + nx + j] << model.r_diag[j];
    }
    return K;
}

template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
OfflineCache<nh, nx, nu> build_offline_cache(const MpcModel<nh, nx, nu>& model) {
    using Cfg = MpcConfig<nh, nx, nu>;
    constexpr std::size_t n_var = Cfg::n_var;

    const auto kkt = assemble_kkt(model);
    const auto sym = mtl::sparse::factorization::sparse_cholesky_symbolic(kkt);
    const auto num = mtl::sparse::factorization::sparse_cholesky_numeric(kkt, sym);
    const auto& L = num.factor();

    if (L.nrows != n_var || L.ncols != n_var)
        throw std::logic_error("build_offline_cache: factor dimension mismatch");

    std::size_t bw = 1;
    for (std::size_t j = 0; j < n_var; ++j)
        for (std::size_t p = L.col_ptr[j]; p < L.col_ptr[j + 1]; ++p)
            bw = std::max(bw, L.row_ind[p] - j + 1);

    mtl::mat::dense2D<float> L_banded(n_var, bw);
    mtl::mat::dense2D<float> LT_banded(n_var, bw);
    for (std::size_t i = 0; i < n_var; ++i)
        for (std::size_t c = 0; c < bw; ++c) {
            L_banded(i, c) = 0.0f;
            LT_banded(i, c) = 0.0f;
        }

    for (std::size_t j = 0; j < n_var; ++j)
        for (std::size_t p = L.col_ptr[j]; p < L.col_ptr[j + 1]; ++p) {
            const std::size_t r = L.row_ind[p];
            const std::size_t k = r - j;
            const double v = L.values[p];
            if (k == 0) {
                L_banded(r, bw - 1) = static_cast<float>(1.0 / v);
                LT_banded(j, 0) = static_cast<float>(1.0 / v);
            } else {
                L_banded(r, bw - 1 - k) = static_cast<float>(v);
                LT_banded(j, k) = static_cast<float>(v);
            }
        }

    auto M_full = assemble_constraints<float>(model);
    // Construct M^T from M. CSR (CRS) -> CSC transposes
    const auto m_csc = mtl::sparse::util::crs_to_csc(M_full);
    // Construct a CSR from that data
    mtl::mat::compressed2D<float> MT_full(
        m_csc.ncols, m_csc.nrows, m_csc.nnz(),
        m_csc.col_ptr.data(), m_csc.row_ind.data(), m_csc.values.data());

    return OfflineCache<nh, nx, nu>{bw, std::move(L_banded), std::move(LT_banded),
                                    std::move(M_full), std::move(MT_full)};
}

} // namespace accelmpc
