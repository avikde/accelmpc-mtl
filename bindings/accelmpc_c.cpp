// Plain C ABI over the fixed-state AccelMPC ADMM solver, for ctypes.
//
// The solver is templated on the horizon nh, so this file instantiates it for the
// horizons in make_solver() and selects one at construction time. The C++ types
// are hidden behind an opaque handle. Build as a shared library (see CMake option
// ACCELMPC_BUILD_CTYPES) and load with python/accelmpc_ctypes.py.

#include "accelmpc/solver.hpp"

#include <cstddef>
#include <memory>

#if defined(_WIN32)
#define ACCELMPC_API __declspec(dllexport)
#else
#define ACCELMPC_API __attribute__((visibility("default")))
#endif

namespace {

// Must match the template defaults in config.hpp.
constexpr std::size_t NX = 12;
constexpr std::size_t NU = 4;
constexpr float DEFAULT_SOLVE_RATE_HZ = 50.0f;

struct Inputs {
	const float* A; // NX x NX, row-major
	const float* B; // NX x NU, row-major
	const float* q; // NX
	const float* r; // NU
	float rho_eq;
	float rho_ineq;
};

template <std::size_t NH> accelmpc::MpcModel<NH, NX, NU> make_model(const Inputs& in) {
	accelmpc::MpcModel<NH, NX, NU> model{};
	for (std::size_t i = 0; i < NX; ++i) {
		for (std::size_t j = 0; j < NX; ++j) model.A(i, j) = in.A[i * NX + j];
		for (std::size_t j = 0; j < NU; ++j) model.B(i, j) = in.B[i * NU + j];
		model.q_diag(i) = in.q[i];
	}
	for (std::size_t j = 0; j < NU; ++j) model.r_diag(j) = in.r[j];
	model.rho_eq = in.rho_eq;
	model.rho_ineq = in.rho_ineq;
	return model;
}

template <std::size_t N> accelmpc::StackVec<N> to_vec(const float* src) {
	accelmpc::StackVec<N> out{};
	for (std::size_t i = 0; i < N; ++i) out(i) = src[i];
	return out;
}

// Type-erased solver so the horizon can be chosen at runtime.
class SolverBase {
  public:
	virtual ~SolverBase() = default;
	virtual int horizon() const = 0;
	virtual int n_var() const = 0;
	virtual int n_constr() const = 0;
	virtual void set_input_bounds(const float* u_min, const float* u_max) = 0;
	virtual void set_xy_bounds(float xy_min, float xy_max) = 0;
	virtual void reset() = 0;
	// x_ref: (nh+1) * NX values, u_ref: nh * NU values. Writes u_0 to u0_out.
	virtual void solve(const float* x0, const float* x_ref, const float* u_ref, std::size_t iters, float* u0_out) = 0;
	virtual void get_z(float* out) const = 0;

	float solve_rate_hz = DEFAULT_SOLVE_RATE_HZ;
};

// Declaration order matters: cache is built from model, solver references cache.
template <std::size_t NH> class Handle final : public SolverBase {
  public:
	using Cfg = accelmpc::MpcConfig<NH, NX, NU>;

	explicit Handle(const Inputs& in)
	    : model_(make_model<NH>(in)), cache_(accelmpc::build_offline_cache(model_)), solver_(model_, cache_) {}

	int horizon() const override { return static_cast<int>(NH); }
	int n_var() const override { return static_cast<int>(Cfg::n_var); }
	int n_constr() const override { return static_cast<int>(Cfg::n_constr); }

	void set_input_bounds(const float* u_min, const float* u_max) override {
		solver_.set_input_bounds(to_vec<NU>(u_min), to_vec<NU>(u_max));
	}

	void set_xy_bounds(float xy_min, float xy_max) override { solver_.set_xy_bounds(xy_min, xy_max); }

	void reset() override { solver_.reset(); }

	void solve(const float* x0, const float* x_ref, const float* u_ref, std::size_t iters, float* u0_out) override {
		solver_.solve(to_vec<NX>(x0), x_ref, u_ref, iters);
		const auto u0 = solver_.first_control();
		for (std::size_t j = 0; j < NU; ++j) u0_out[j] = u0(j);
	}

	void get_z(float* out) const override {
		const auto& z = solver_.z();
		for (std::size_t i = 0; i < Cfg::n_var; ++i) out[i] = z(i);
	}

  private:
	accelmpc::MpcModel<NH, NX, NU> model_;
	accelmpc::OfflineCache<NH, NX, NU> cache_;
	accelmpc::AdmmSolver<NH, NX, NU> solver_;
};

template <std::size_t NH> std::unique_ptr<SolverBase> make_handle(const Inputs& in) {
	return std::make_unique<Handle<NH>>(in);
}

// Horizons compiled into the library (fig6: H=20, fig7: H=27). Add a case to support another H.
std::unique_ptr<SolverBase> make_solver(int nh, const Inputs& in) {
	switch (nh) {
	case 20: return make_handle<20>(in);
	case 27: return make_handle<27>(in);
	default: return nullptr;
	}
}

SolverBase* as_solver(void* handle) { return static_cast<SolverBase*>(handle); }

} // namespace

extern "C" {

// Returns an opaque handle, or nullptr if nh is unsupported or the offline cache could not be built.
ACCELMPC_API void* accelmpc_create(int nh, const float* A, const float* B, const float* q, const float* r, float rho_eq,
                                  float rho_ineq) {
	if (nh <= 0 || !A || !B || !q || !r) return nullptr;
	try {
		return make_solver(nh, Inputs{A, B, q, r, rho_eq, rho_ineq}).release();
	} catch (...) {
		return nullptr;
	}
}

ACCELMPC_API void accelmpc_destroy(void* handle) { delete as_solver(handle); }

// Runs `iters` ADMM iterations from x0 towards the reference trajectory; writes u_0 to u0_out.
// x_ref has (H+1)*nx values and u_ref has H*nu values, stage-major. Returns 0 on success, -1 on bad arguments.
ACCELMPC_API int accelmpc_solve(void* handle, const float* x0, const float* x_ref, const float* u_ref, int iters,
                               float* u0_out) {
	if (!handle || !x0 || !x_ref || !u_ref || !u0_out || iters < 0) return -1;
	as_solver(handle)->solve(x0, x_ref, u_ref, static_cast<std::size_t>(iters), u0_out);
	return 0;
}

ACCELMPC_API void accelmpc_set_input_bounds(void* handle, const float* u_min, const float* u_max) {
	if (!handle || !u_min || !u_max) return;
	as_solver(handle)->set_input_bounds(u_min, u_max);
}

ACCELMPC_API void accelmpc_set_xy_bounds(void* handle, float xy_min, float xy_max) {
	if (!handle) return;
	as_solver(handle)->set_xy_bounds(xy_min, xy_max);
}

ACCELMPC_API void accelmpc_reset(void* handle) {
	if (!handle) return;
	as_solver(handle)->reset();
}

// Solve rate in Hz at which the caller runs the controller. Defaults to 50 Hz.
// Returns 0 on success, -1 on bad arguments.
ACCELMPC_API int accelmpc_set_solve_rate(void* handle, float hz) {
	if (!handle || !(hz > 0.0f)) return -1;
	as_solver(handle)->solve_rate_hz = hz;
	return 0;
}

ACCELMPC_API float accelmpc_get_solve_rate(void* handle) {
	return handle ? as_solver(handle)->solve_rate_hz : 0.0f;
}

// Copies the last primal solution z (length n_var) into out.
ACCELMPC_API void accelmpc_get_z(void* handle, float* out) {
	if (!handle || !out) return;
	as_solver(handle)->get_z(out);
}

// Reports the dimensions of this handle's horizon.
ACCELMPC_API void accelmpc_dims(void* handle, int* nh, int* nx, int* nu, int* n_var, int* n_constr) {
	if (!handle) return;
	const auto* solver = as_solver(handle);
	if (nh) *nh = solver->horizon();
	if (nx) *nx = static_cast<int>(NX);
	if (nu) *nu = static_cast<int>(NU);
	if (n_var) *n_var = solver->n_var();
	if (n_constr) *n_constr = solver->n_constr();
}

} // extern "C"
