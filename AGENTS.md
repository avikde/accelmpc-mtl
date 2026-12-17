This is a minimal implementation of [AccelMPC](https://arxiv.org/html/2609.09380v2) with [MTL5](https://stillwater-sc.github.io/mtl5/).

## Architecture

- Inner ADMM iteration kernels (`banded_trisolve` and MTL5 `mult` on stack-allocated `dense_vector`s) are free of dynamic memory allocation and operate on `float` (`float32`).
- **MTL5** manages the offline sparse matrix assembly (`inserter` with `update_plus`), sparse matrix-matrix multiplication (`spgemm` for $M^T \Sigma M$), sparse Cholesky factorization (`compressed2D`, `sparse_cholesky`), `dense2D` banded factor storage, and online sparse `mult`.
- Online ADMM uses the **full sparse** constraint matrix mapping (`M_full` and `MT_full` in CSR format).

## Code Style

- All C++ code must be formatted with `.clang-format` at the repository root. Run `clang-format -i` on any new or modified `.hpp` and `.cpp` files before finishing a change.
- Do not reformat unrelated code or files you did not otherwise touch.

```text
accelmpc-mtl/
├── CMakeLists.txt                # Project definition and MTL5 FetchContent
├── include/accelmpc/
│   ├── config.hpp                # Dimensions nh=27, nx=12, nu=4, stage_size=nx+nu, derived sizes
│   ├── offline_cache.hpp           # Offline KKT assembly (spgemm) & float32 banded Cholesky extractor
│   ├── banded_trisolve.hpp       # Sliding-window O(bw * n_var) forward/backward substitution
│   └── solver.hpp                # Minimal float32 sparse AdmmSolver<nh, nx, nu>
└── tests/
    ├── CMakeLists.txt
    ├── test_offline_cache.cpp      # Verify KKT assembly, banded L/L^T extraction, and banded solve
    └── test_solver.cpp           # Verify end-to-end ADMM convergence and control bounds
```

## Future Steps

- **Precision optimization:** Parameterize inner kernels over `(Scalar, Accumulator)` and integrate Stillwater **Universal** (`fixpnt`, `posit`, `cfloat`, `quire`) and Vitis HLS `ap_fixed` to evaluate minimum bit-widths on PC, Ventuno Q, and FPGA targets.
- **Staged operator mapping:** Add the AccelMPC `staged` operator version (using stack-allocated $12 \times 12$ $A$ and $12 \times 4$ $B$ blocks instead of the full sparse constraint matrix) to compare memory/LUT usage against the sparse version.

## Deployment/Test Targets

- **CPU (Arduino Ventuno Q / Qualcomm Rubik Pi):** Compile with `-march=armv8.2-a+dotprod+fp16`.
- **FPGA (PYNQ-Z2 Zynq-7020):** Run MTL5 offline setup on the ARM Cortex-A9, write the banded Cholesky matrices into shared memory/BRAM via AXI, and trigger the PL solver.
