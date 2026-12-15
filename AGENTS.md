This is a minimal implementation of [AccelMPC](https://arxiv.org/html/2609.09380v2) with [MTL5](https://stillwater-sc.github.io/mtl5/).

## Architecture

- Inner ADMM iteration kernels (`banded_trisolve` and sparse matrix-vector multiply) are free of dynamic memory allocation and operate on `float` (`float32`).
- **MTL5** manages the offline sparse Cholesky factorization (`compressed2D`, `sparse_cholesky`) and `dense2D` banded factor storage.
- Online ADMM uses the **full sparse** constraint matrix mapping (`M_full` and `MT_full` in CSR format).

```text
accelmpc-mtl/
├── CMakeLists.txt                # Project definition and MTL5 FetchContent
├── include/accelmpc/
│   ├── config.hpp                # Dimensions nh=27, nx=12, nu=4, stage_size=nx+nu, derived sizes
│   ├── banded_chol.hpp           # Offline KKT assembly & float32 banded Cholesky extractor (M_full, MT_full)
│   ├── banded_trisolve.hpp       # Sliding-window O(bw * n_var) forward/backward substitution
│   └── solver.hpp                # Minimal float32 sparse AdmmSolver<Config>
└── tests/
    ├── CMakeLists.txt
    ├── test_banded_chol.cpp      # Verify KKT assembly, banded L/L^T extraction, and banded solve
    └── test_solver.cpp           # Verify end-to-end ADMM convergence and control bounds
```

## Future Steps

- **Precision optimization:** Parameterize inner kernels over `(Scalar, Accumulator)` and integrate Stillwater **Universal** (`fixpnt`, `posit`, `cfloat`, `quire`) and Vitis HLS `ap_fixed` to evaluate minimum bit-widths on PC, Ventuno Q, and FPGA targets.
- **Staged operator mapping:** Add the AccelMPC `staged` operator version (using stack-allocated $12 \times 12$ $A$ and $12 \times 4$ $B$ blocks instead of the full sparse constraint matrix) to compare memory/LUT usage against the sparse version.

## Deployment/Test Targets

- **CPU (Arduino Ventuno Q / Qualcomm Rubik Pi):** Compile with `-march=armv8.2-a+dotprod+fp16`.
- **FPGA (PYNQ-Z2 Zynq-7020):** Run MTL5 offline setup on the ARM Cortex-A9, write the banded Cholesky matrices into shared memory/BRAM via AXI, and trigger the PL solver.
