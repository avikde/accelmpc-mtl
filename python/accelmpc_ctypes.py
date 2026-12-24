"""ctypes bindings for the AccelMPC C ABI (bindings/accelmpc_c.cpp).

Pure standard library -- no numpy or pybind11 required. Build the shared
library first:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

Then:

    from accelmpc_ctypes import AccelMpc
    mpc = AccelMpc(H, A, B, q, r, rho_eq=10.0, rho_ineq=1.0, solve_rate_hz=50.0)
    mpc.set_input_bounds([-5, -5, -5, -5], [5, 5, 5, 5])
    u0 = mpc.solve(x0, x_ref, u_ref, iters=20)

H is the prediction horizon; it must be one of SUPPORTED_HORIZONS. A, B, q, r
are flat row-major sequences (nested sequences and numpy arrays also work).
x_ref is the state reference over the horizon, (H+1) rows of NX values, and
u_ref is the input reference, H rows of NU values. Set ACCELMPC_C_LIB to
override the shared-library path.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

NX = 12
NU = 4
SUPPORTED_HORIZONS = (20, 27)  # fig6 and fig7 horizons
DEFAULT_SOLVE_RATE_HZ = 50.0

_FloatPtr = ctypes.POINTER(ctypes.c_float)


def _lib_names() -> tuple[str, ...]:
    return ("libaccelmpc_c.so", "libaccelmpc_c.dylib", "accelmpc_c.dll")


def find_library(path: str | os.PathLike | None = None) -> Path:
    """Locate the ctypes shared library, overriding via ACCELMPC_C_LIB."""
    if path is not None:
        return Path(path)
    env = os.environ.get("ACCELMPC_C_LIB")
    if env:
        return Path(env)

    root = Path(__file__).resolve().parent.parent
    search = [
        root / "build",
        root / "build" / "Release",
        root / "build" / "Debug",
        root / "build" / "RelWithDebInfo",
        Path.cwd() / "build",
    ]
    for directory in search:
        for name in _lib_names():
            candidate = directory / name
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        "accelmpc_c shared library not found; build it with "
        "'cmake -S . -B build && cmake --build build' or set ACCELMPC_C_LIB"
    )


def load_library(path: str | os.PathLike | None = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(find_library(path)))
    lib.accelmpc_create.argtypes = [
        ctypes.c_int,
        _FloatPtr,
        _FloatPtr,
        _FloatPtr,
        _FloatPtr,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.accelmpc_create.restype = ctypes.c_void_p
    lib.accelmpc_destroy.argtypes = [ctypes.c_void_p]
    lib.accelmpc_destroy.restype = None
    lib.accelmpc_solve.argtypes = [
        ctypes.c_void_p,
        _FloatPtr,
        _FloatPtr,
        _FloatPtr,
        ctypes.c_int,
        _FloatPtr,
    ]
    lib.accelmpc_solve.restype = ctypes.c_int
    lib.accelmpc_set_input_bounds.argtypes = [ctypes.c_void_p, _FloatPtr, _FloatPtr]
    lib.accelmpc_set_input_bounds.restype = None
    lib.accelmpc_set_xy_bounds.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.accelmpc_set_xy_bounds.restype = None
    lib.accelmpc_reset.argtypes = [ctypes.c_void_p]
    lib.accelmpc_reset.restype = None
    lib.accelmpc_set_solve_rate.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.accelmpc_set_solve_rate.restype = ctypes.c_int
    lib.accelmpc_get_solve_rate.argtypes = [ctypes.c_void_p]
    lib.accelmpc_get_solve_rate.restype = ctypes.c_float
    lib.accelmpc_get_z.argtypes = [ctypes.c_void_p, _FloatPtr]
    lib.accelmpc_get_z.restype = None
    lib.accelmpc_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.accelmpc_dims.restype = None
    return lib


def _flatten(values):
    for value in values:
        if isinstance(value, (list, tuple)):
            yield from _flatten(value)
        else:
            yield value


def _f32(values, n: int):
    flat = values.ravel() if hasattr(values, "ravel") else list(_flatten(values))
    if len(flat) != n:
        raise ValueError(f"expected {n} values, got {len(flat)}")
    return (ctypes.c_float * n)(*[float(v) for v in flat])


class AccelMpc:
    """ADMM MPC solver with prediction horizon H (nx=12, nu=4)."""

    def __init__(self, H: int, A, B, q, r, rho_eq: float = 1.0, rho_ineq: float = 1.0,
                 solve_rate_hz: float = DEFAULT_SOLVE_RATE_HZ, lib_path=None):
        if H not in SUPPORTED_HORIZONS:
            raise ValueError(f"H={H} is not compiled in; supported: {SUPPORTED_HORIZONS}")
        self._lib = load_library(lib_path)
        self._handle = self._lib.accelmpc_create(
            int(H),
            _f32(A, NX * NX),
            _f32(B, NX * NU),
            _f32(q, NX),
            _f32(r, NU),
            rho_eq,
            rho_ineq,
        )
        if not self._handle:
            raise RuntimeError("accelmpc_create failed (offline cache could not be built)")
        self.solve_rate_hz = solve_rate_hz
        nh, _, _, n_var, n_constr = self._dims()
        self.horizon = nh
        self.n_var = n_var
        self.n_constr = n_constr

    @property
    def solve_rate_hz(self) -> float:
        return float(self._lib.accelmpc_get_solve_rate(self._handle))

    @solve_rate_hz.setter
    def solve_rate_hz(self, hz: float) -> None:
        if self._lib.accelmpc_set_solve_rate(self._handle, float(hz)) != 0:
            raise ValueError(f"solve rate must be positive, got {hz}")

    def solve(self, x0, x_ref, u_ref, iters: int = 20) -> list[float]:
        """Returns the first control u_0 for the state x0 and the reference over the horizon.

        x_ref: (H+1) x NX state reference, stage k at time k / solve_rate_hz.
        u_ref: H x NU input reference.
        """
        u0 = (ctypes.c_float * NU)()
        rc = self._lib.accelmpc_solve(
            self._handle,
            _f32(x0, NX),
            _f32(x_ref, (self.horizon + 1) * NX),
            _f32(u_ref, self.horizon * NU),
            int(iters),
            u0,
        )
        if rc != 0:
            raise RuntimeError(f"accelmpc_solve failed with code {rc}")
        return list(u0)

    def set_input_bounds(self, u_min, u_max) -> None:
        self._lib.accelmpc_set_input_bounds(self._handle, _f32(u_min, NU), _f32(u_max, NU))

    def set_xy_bounds(self, xy_min: float, xy_max: float) -> None:
        self._lib.accelmpc_set_xy_bounds(self._handle, xy_min, xy_max)

    def reset(self) -> None:
        self._lib.accelmpc_reset(self._handle)

    def z(self) -> list[float]:
        out = (ctypes.c_float * self.n_var)()
        self._lib.accelmpc_get_z(self._handle, out)
        return list(out)

    def _dims(self) -> tuple[int, int, int, int, int]:
        vals = [ctypes.c_int() for _ in range(5)]
        self._lib.accelmpc_dims(self._handle, *(ctypes.byref(v) for v in vals))
        return tuple(v.value for v in vals)

    def close(self) -> None:
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self._lib.accelmpc_destroy(handle)

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
