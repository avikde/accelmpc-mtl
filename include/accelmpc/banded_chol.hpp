#pragma once

// Offline builder: assembles the ADMM KKT matrix (P + M^T Sigma M) and stacked
// constraint matrix M_full from the linearized model (A, B, Q, R), factors the
// KKT with MTL5 sparse Cholesky (natural order), and extracts L and L^T into
// float32 banded tables. Port of build_kkt_sparse,
// build_full_constraint_matrix_sparse, and the sparse banded converters in
// ADMM_FPGA/scripts/header_generator.py.
//
// Banded layout (row i of L holds columns i-bw+1 .. i):
//   L_banded(i, bw-1-k)  = L(i, i-k),  k = 0..bw-1, so column bw-1 is the diagonal
//   LT_banded(i, k)      = L(i+k, i),  k = 0..bw-1, so column 0 is the diagonal
// The diagonal entries store reciprocals 1 / L(i,i), so the solves multiply.

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <utility>

#include <mtl/mat/compressed2D.hpp>
#include <mtl/mat/dense2D.hpp>
#include <mtl/mat/inserter.hpp>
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

namespace detail {

template <std::size_t R, std::size_t C>
using Mat = std::array<std::array<double, C>, R>;

template <std::size_t R, std::size_t C>
Mat<C, R> transpose(const Mat<R, C>& a) {
    Mat<C, R> t{};
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j)
            t[j][i] = a[i][j];
    return t;
}

template <std::size_t R, std::size_t K, std::size_t C>
Mat<R, C> multiply(const Mat<R, K>& a, const Mat<K, C>& b) {
    Mat<R, C> p{};
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t j = 0; j < C; ++j)
                p[i][j] += a[i][k] * b[k][j];
    return p;
}

template <std::size_t R, std::size_t C>
Mat<R, C> scaled(const Mat<R, C>& a, double s) {
    Mat<R, C> p{};
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j)
            p[i][j] = s * a[i][j];
    return p;
}

template <std::size_t N>
Mat<N, N> identity() {
    Mat<N, N> I{};
    for (std::size_t i = 0; i < N; ++i)
        I[i][i] = 1.0;
    return I;
}

using Triplets = std::map<std::pair<std::size_t, std::size_t>, double>;

template <std::size_t R, std::size_t C>
void add_block(Triplets& t, std::size_t r0, std::size_t c0, const Mat<R, C>& blk) {
    for (std::size_t r = 0; r < R; ++r)
        for (std::size_t c = 0; c < C; ++c)
            if (blk[r][c] != 0.0)
                t[{r0 + r, c0 + c}] += blk[r][c];
}

template <typename Scalar = double>
mtl::mat::compressed2D<Scalar> to_compressed(const Triplets& t,
                                             std::size_t rows,
                                             std::size_t cols) {
    mtl::mat::compressed2D<Scalar> M(rows, cols);
    {
        mtl::mat::inserter<mtl::mat::compressed2D<Scalar>> ins(M);
        for (const auto& [rc, v] : t)
            ins[rc.first][rc.second] << static_cast<Scalar>(v);
    }
    return M;
}

template <typename Scalar>
mtl::mat::compressed2D<Scalar> transpose_csr(const mtl::mat::compressed2D<Scalar>& A) {
    mtl::mat::compressed2D<Scalar> AT(A.num_cols(), A.num_rows());
    {
        mtl::mat::inserter<mtl::mat::compressed2D<Scalar>> ins(AT);
        const auto& starts = A.ref_major();
        const auto& indices = A.ref_minor();
        const auto& data = A.ref_data();
        for (std::size_t r = 0; r < A.num_rows(); ++r)
            for (std::size_t p = starts[r]; p < starts[r + 1]; ++p)
                ins[indices[p]][r] << data[p];
    }
    return AT;
}

} // namespace detail

// Interleaved variable layout [x_0, u_0, x_1, u_1, ..., x_{nh}], stage_size = nx + nu.
// KKT = P + M^T Sigma M = P + rho_eq * M_eq^T M_eq + rho_ineq * M_ineq^T M_ineq.
template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
mtl::mat::compressed2D<double> assemble_kkt(const MpcModel<nh, nx, nu>& model) {
    using namespace detail;
    using Cfg = MpcConfig<nh, nx, nu>;
    constexpr std::size_t s = Cfg::stage_size;
    const double rho_eq = model.rho_eq;
    const double rho_ineq = model.rho_ineq;

    const auto& A = model.A;
    const auto& B = model.B;
    const auto At = transpose(A);
    const auto Bt = transpose(B);
    const auto aTa = multiply(At, A);
    const auto aTb = multiply(At, B);
    const auto bTa = multiply(Bt, A);
    const auto bTb = multiply(Bt, B);
    const auto I = identity<nx>();

    Triplets t;

    // P: block diagonal Q, R, Q, R, ..., Q (terminal Q at x_{nh}).
    for (std::size_t k = 0; k <= nh; ++k)
        for (std::size_t i = 0; i < nx; ++i)
            t[{k * s + i, k * s + i}] += model.q_diag[i];
    for (std::size_t k = 0; k < nh; ++k)
        for (std::size_t j = 0; j < nu; ++j)
            t[{k * s + nx + j, k * s + nx + j}] += model.r_diag[j];

    // Initial condition x_0 = x_init.
    add_block(t, 0, 0, scaled(I, rho_eq));

    // Dynamics x_{k+1} - A x_k - B u_k = 0.
    for (std::size_t k = 0; k < nh; ++k) {
        const std::size_t xk = k * s;
        const std::size_t uk = xk + nx;
        const std::size_t xk1 = xk + s;

        add_block(t, xk, xk, scaled(aTa, rho_eq));
        add_block(t, xk, uk, scaled(aTb, rho_eq));
        add_block(t, xk, xk1, scaled(At, -rho_eq));

        add_block(t, uk, xk, scaled(bTa, rho_eq));
        add_block(t, uk, uk, scaled(bTb, rho_eq));
        add_block(t, uk, xk1, scaled(Bt, -rho_eq));

        add_block(t, xk1, xk, scaled(A, -rho_eq));
        add_block(t, xk1, uk, scaled(B, -rho_eq));
        add_block(t, xk1, xk1, scaled(I, rho_eq));
    }

    // Input box rows.
    for (std::size_t k = 0; k < nh; ++k) {
        const std::size_t uk = k * s + nx;
        for (std::size_t j = 0; j < nu; ++j)
            t[{uk + j, uk + j}] += rho_ineq;
    }

    // State box rows (x and y) for k = 1..nh.
    for (std::size_t k = 1; k <= nh; ++k) {
        const std::size_t xk = k * s;
        t[{xk, xk}] += rho_ineq;
        t[{xk + 1, xk + 1}] += rho_ineq;
    }

    return to_compressed<double>(t, Cfg::n_var, Cfg::n_var);
}

// Builds stacked constraint matrix M_full = [M_eq; M_ineq].
// Rows: [initial condition; dynamics; input box (per stage); x/y box (k=1..nh)].
template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
mtl::mat::compressed2D<float> assemble_constraints(const MpcModel<nh, nx, nu>& model) {
    using namespace detail;
    using Cfg = MpcConfig<nh, nx, nu>;
    constexpr std::size_t s = Cfg::stage_size;

    const auto I = identity<nx>();
    const auto neg_A = scaled(model.A, -1.0);
    const auto neg_B = scaled(model.B, -1.0);

    Triplets t;

    add_block(t, 0, 0, I);
    for (std::size_t k = 0; k < nh; ++k) {
        const std::size_t r0 = (k + 1) * nx;
        const std::size_t xk = k * s;
        const std::size_t uk = xk + nx;
        const std::size_t xk1 = xk + s;
        add_block(t, r0, xk1, I);
        add_block(t, r0, xk, neg_A);
        add_block(t, r0, uk, neg_B);
    }

    std::size_t row = Cfg::n_eq;
    for (std::size_t k = 0; k < nh; ++k) {
        const std::size_t uk = k * s + nx;
        for (std::size_t j = 0; j < nu; ++j)
            t[{row + j, uk + j}] += 1.0;
        row += nu;
    }
    for (std::size_t k = 1; k <= nh; ++k) {
        const std::size_t xk = k * s;
        t[{row, xk}] += 1.0;
        ++row;
        t[{row, xk + 1}] += 1.0;
        ++row;
    }

    if (row != Cfg::n_constr)
        throw std::logic_error("assemble_constraints: row count mismatch");

    return to_compressed<float>(t, Cfg::n_constr, Cfg::n_var);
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

    auto M_full = assemble_constraints(model);
    auto MT_full = detail::transpose_csr(M_full);

    return OfflineCache<nh, nx, nu>{bw, std::move(L_banded), std::move(LT_banded),
                                    std::move(M_full), std::move(MT_full)};
}

} // namespace accelmpc
