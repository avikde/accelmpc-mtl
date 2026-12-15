#pragma once

#include <cstddef>

namespace accelmpc {

// Fixed problem dimensions matching ADMM_FPGA / AccelMPC paper defaults (nh=27, nx=12, nu=4).
// The decision vector is interleaved by stage: [x_0, u_0, x_1, u_1, ..., x_{nh-1}, u_{nh-1}, x_{nh}],
// so each stage k = 0..nh-1 occupies `stage_size = nx + nu` variables.
template <std::size_t nh = 27, std::size_t nx = 12, std::size_t nu = 4>
struct MpcConfig {
    static constexpr std::size_t stage_size = nx + nu;  // variables per stage (x_k, u_k)
    static constexpr std::size_t n_var = (nh + 1) * nx + nh * nu;
    static constexpr std::size_t n_eq = (nh + 1) * nx;
    static constexpr std::size_t n_ineq = nh * nu + 2 * nh;
    static constexpr std::size_t n_constr = n_eq + n_ineq;
};

} // namespace accelmpc
