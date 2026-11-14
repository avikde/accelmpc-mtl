#pragma once

#include <cstddef>

namespace accelmpc {

// Fixed problem dimensions (matching ADMM_FPGA defaults: N=12, M=4, H=27).
template <std::size_t H = 27, std::size_t N = 12, std::size_t M = 4>
struct MpcConfig {
    static constexpr std::size_t horizon = H;
    static constexpr std::size_t nx = N;
    static constexpr std::size_t nu = M;
    static constexpr std::size_t stage_size = N + M;
    static constexpr std::size_t n_var = (H + 1) * N + H * M;
    static constexpr std::size_t n_eq = (H + 1) * N;
    static constexpr std::size_t n_ineq = H * M + 2 * H;
    static constexpr std::size_t n_constr = n_eq + n_ineq;
};

} // namespace accelmpc
