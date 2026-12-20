// Plain C ABI over the fixed-dimension AccelMPC ADMM solver, for ctypes.
//
// The solver is header-only and templated, so this file instantiates it once
// for the default dimensions (nh=27, nx=12, nu=4) and hides the C++ types
// behind an opaque handle. Build as a shared library (see CMake option
// ACCELMPC_BUILD_CTYPES) and load with python/accelmpc_ctypes.py.

#include "accelmpc/solver.hpp"

#include <cstddef>

#if defined(_WIN32)
#define ACCELMPC_API __declspec(dllexport)
#else
#define ACCELMPC_API __attribute__((visibility("default")))
#endif

namespace {

using Model = accelmpc::MpcModel<>;
using Cache = accelmpc::OfflineCache<>;
using Solver = accelmpc::AdmmSolver<>;
using Cfg = accelmpc::MpcConfig<>;

// Must match the template defaults in config.hpp.
constexpr std::size_t NH = 27;
constexpr std::size_t NX = 12;
constexpr std::size_t NU = 4;

// A is NX x NX and B is NX x NU, both row-major; q is NX and r is NU.
Model make_model(const float* A, const float* B, const float* q, const float* r, float rho_eq, float rho_ineq) {
	Model model{};
	for (std::size_t i = 0; i < NX; ++i) {
		for (std::size_t j = 0; j < NX; ++j) model.A(i, j) = A[i * NX + j];
		for (std::size_t j = 0; j < NU; ++j) model.B(i, j) = B[i * NU + j];
		model.q_diag(i) = q[i];
	}
	for (std::size_t j = 0; j < NU; ++j) model.r_diag(j) = r[j];
	model.rho_eq = rho_eq;
	model.rho_ineq = rho_ineq;
	return model;
}

// Declaration order matters: cache is built from model, solver references cache.
struct Handle {
	Model model;
	Cache cache;
	Solver solver;

	Handle(const float* A, const float* B, const float* q, const float* r, float rho_eq, float rho_ineq)
	    : model(make_model(A, B, q, r, rho_eq, rho_ineq)), cache(accelmpc::build_offline_cache(model)),
	      solver(model, cache) {}
};

template <std::size_t N> accelmpc::StackVec<N> to_vec(const float* src) {
	accelmpc::StackVec<N> out{};
	for (std::size_t i = 0; i < N; ++i) out(i) = src[i];
	return out;
}

} // namespace

extern "C" {

// Returns an opaque handle, or nullptr if the offline cache could not be built.
ACCELMPC_API void* accelmpc_create(const float* A, const float* B, const float* q, const float* r, float rho_eq,
                                  float rho_ineq) {
	if (!A || !B || !q || !r) return nullptr;
	try {
		return new Handle(A, B, q, r, rho_eq, rho_ineq);
	} catch (...) {
		return nullptr;
	}
}

ACCELMPC_API void accelmpc_destroy(void* handle) { delete static_cast<Handle*>(handle); }

// Runs `iters` ADMM iterations from x0 towards (x_ref, u_ref); writes u_0 to u0_out.
// Returns 0 on success, -1 on bad arguments.
ACCELMPC_API int accelmpc_solve(void* handle, const float* x0, const float* x_ref, const float* u_ref, int iters,
                               float* u0_out) {
	if (!handle || !x0 || !x_ref || !u_ref || !u0_out || iters < 0) return -1;
	auto& solver = static_cast<Handle*>(handle)->solver;

	const auto x0v = to_vec<NX>(x0);
	const auto xrv = to_vec<NX>(x_ref);
	const auto urv = to_vec<NU>(u_ref);
	solver.solve(x0v, xrv, urv, static_cast<std::size_t>(iters));

	const auto u0 = solver.first_control();
	for (std::size_t j = 0; j < NU; ++j) u0_out[j] = u0(j);
	return 0;
}

ACCELMPC_API void accelmpc_set_input_bounds(void* handle, const float* u_min, const float* u_max) {
	if (!handle || !u_min || !u_max) return;
	static_cast<Handle*>(handle)->solver.set_input_bounds(to_vec<NU>(u_min), to_vec<NU>(u_max));
}

ACCELMPC_API void accelmpc_set_xy_bounds(void* handle, float xy_min, float xy_max) {
	if (!handle) return;
	static_cast<Handle*>(handle)->solver.set_xy_bounds(xy_min, xy_max);
}

ACCELMPC_API void accelmpc_reset(void* handle) {
	if (!handle) return;
	static_cast<Handle*>(handle)->solver.reset();
}

// Copies the last primal solution z (length n_var) into out.
ACCELMPC_API void accelmpc_get_z(void* handle, float* out) {
	if (!handle || !out) return;
	const auto& z = static_cast<Handle*>(handle)->solver.z();
	for (std::size_t i = 0; i < Cfg::n_var; ++i) out[i] = z(i);
}

// Reports the compiled-in dimensions.
ACCELMPC_API void accelmpc_dims(int* nh, int* nx, int* nu, int* n_var, int* n_constr) {
	if (nh) *nh = static_cast<int>(NH);
	if (nx) *nx = static_cast<int>(NX);
	if (nu) *nu = static_cast<int>(NU);
	if (n_var) *n_var = static_cast<int>(Cfg::n_var);
	if (n_constr) *n_constr = static_cast<int>(Cfg::n_constr);
}

} // extern "C"
