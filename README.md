# accelmpc-mtl
Minimal [AccelMPC](https://arxiv.org/html/2609.09380v2) implementation with [MTL5](https://stillwater-sc.github.io/mtl5/) using `float32` arithmetic and the full sparse operator mapping.

## Architecture

**Header Architecture (`include/accelmpc/`)**
- `include/accelmpc/config.hpp`: Fixed problem dimensions (`MpcConfig<nh, nx, nu>`).
- `include/accelmpc/offline_cache.hpp`: Offline constraint matrix assembly (`M_full`, `MT_full`), KKT assembly via MTL5 `spgemm` ($P + M^T \Sigma M$), MTL5 `sparse_cholesky` factorization, and extraction of `float32` banded factors (`L_banded`, `LT_banded`).
- `include/accelmpc/banded_trisolve.hpp`: Allocation-free sliding-window `float32` forward and backward banded substitution (`banded_forward_solve`, `banded_backward_solve`, `banded_cholesky_solve`).
- `include/accelmpc/solver.hpp`: Minimal `AdmmSolver<nh, nx, nu>` using stack-allocated MTL5 `dense_vector` (`tag::on_stack`), MTL5 `mult` for sparse matrix-vector products (`MT_full` and `M_full`), and `banded_cholesky_solve`.

**Tests (`tests/`)**
- `tests/test_offline_cache.cpp`: Verifies `float32` $L L^T = K$, `LT_banded` transpose layout, `banded_cholesky_solve`, and `M_full` / `MT_full` structure.
- `tests/test_solver.cpp`: Verifies end-to-end ADMM primal residual convergence, input box constraint satisfaction, and control response.

## Build and test

Get MTL5 (shallow clone next to this repo):
```sh
git clone --depth 1 https://github.com/stillwater-sc/mtl5.git ../mtl5
```

Build:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```
To debug, pass `CMAKE_BUILD_TYPE=Debug`.
To build against a different MTL5 checkout, pass `-DMTL5_SOURCE_DIR=/path/to/mtl5` when configuring.

Test:
```sh
ctest --test-dir build --output-on-failure
```
Or run the test binaries directly:
- `./build/tests/test_offline_cache`: verifies KKT assembly, banded Cholesky extraction, and sliding-window banded substitution.
- `./build/tests/test_solver`: verifies end-to-end ADMM convergence and constraint satisfaction.

## Python simulation

The C ABI shim in `bindings/accelmpc_c.cpp` exposes the fixed-dimension solver
behind an opaque handle. It is built as a shared library by default, and `python/accelmpc_ctypes.py` loads it with the standard-library `ctypes` module.

`python/quad_sim.py` runs a closed-loop MuJoCo Bitcraze Crazyflie 2 (`python/models/bitcraze_crazyflie_2/scene.xml`, from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), MIT)
with the MPC model of the AccelMPC paper. The state is `[p, rp, v, omega]` with a
Gibbs attitude `rp`, and the input is normalized motor commands in `[0, 1]`, solved
as deviations from hover. `paper_model.py` assembles the linearized model, and the
motor commands go through the paper's mixer (`crazyflie_model.py`, `parameters.py`,
and `trajectory_generator.py` are copies of `A2R-Lab/ADMM_FPGA/scripts` at commit
[`6883e4b`](https://github.com/A2R-Lab/ADMM_FPGA/tree/6883e4b3ac66c986665ced692e66b30a7c56e66d/scripts),
the revision pinned by [AccelMPC](https://github.com/A2R-Lab/AccelMPC)). Nominal plant constants
match `vitis_projects/ADMM/ADMM_closed_loop_tb.cpp` in that commit; the testbench's plant-mismatch
knobs (mass, thrust, torque scales, damping) are not used here. The one exception is drag: the MPC
model subtracts `MPC_LINEAR_DRAG_* = 0.12 N/(m/s)` from its velocity dynamics (`-2.5 m/s²` per `1 m/s`
at `0.048 kg`), while `quad_sim.py` applies upstream `ADMM_closed_loop_tb.cpp`'s linear drag
(`0.08 N/(m/s)` in XY, `0.12 N/(m/s)` in Z) and disables MuJoCo's ~40× weaker passive fluid drag.

```sh
uv sync                                          # creates .venv with numpy, mujoco, autograd, matplotlib
uv run python python/quad_sim.py                 # hold a setpoint, prints tracking
uv run python python/quad_sim.py --viewer       # interactive MuJoCo viewer
uv run python python/test_ctypes.py             # solver wrapper smoke test
```

`quad_sim.py` also takes `--target X Y Z` and `--duration S`.

### AccelMPC baseline comparison

Run a paper experiment, then compare its tracking metrics with the paper's reported values:

- figure8: figure-eight, H=27, K=9 (paper Fig. 6 setup, footnote 3)
- star: constrained star 1 kHz (paper Fig. 7)
```sh
uv run python python/quad_sim.py --experiment figure8
uv run python python/quad_sim.py --experiment star
```
- print results:
```sh
uv run python python/paper_metrics.py --experiment figure8
uv run python python/paper_metrics.py --experiment star
```

## Future Steps
- **Precision optimization:** Integrate Stillwater Universal (`fixpnt`, `posit`, `cfloat`, `quire`) and Vitis HLS `ap_fixed` to sweep reduced-precision representations and find the minimum bit-width that maintains closed-loop flight stability.
- **Staged operator mapping:** Add the AccelMPC `staged` $(A, B)$ operator implementation alongside the full sparse matrix version to reduce memory footprint for resource-constrained FPGA targets.
- Review [zero-copy views](https://stillwater-sc.github.io/mtl5/examples/zero-copy-overlay/) for these

## References
- [AccelMPC](https://a2r-lab.org/publication/accelmpc/)
- [AccelMPC paper](https://arxiv.org/html/2609.09380v2)
- [AccelMPC FPGA ADMM solver](https://github.com/A2R-Lab/ADMM_FPGA)
- [MTL5](https://stillwater-sc.github.io/mtl5/)
- [Branes Reflex repo](https://github.com/branes-ai/reflex)
