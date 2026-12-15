
This is an implementation of [AccelMPC](https://arxiv.org/html/2609.09380v2) with [MTL](https://stillwater-sc.github.io/mtl5/).

## Architecture

General principle:

- Keep the inner ADMM iteration kernels (`banded_trisolve` and `staged_op`) free of dynamic memory allocation and parameterized over `(Scalar, Accumulator, IndexableView)`.
- **MTL5** manages the offline sparse Cholesky factorization, `ell_matrix` / `dense2D` memory management, and CPU SIMD / KPU / BLAS dispatch.
- **Universal** lets you swap `fixpnt`, `posit`, `cfloat`, and `lns` in software on your PC or Ventuno Q to find the minimum bit-width that still flies the drone safely.

Organization:

```text
accelmpc-mtl/
├── CMakeLists.txt
├── cmake/
│   └── deps.cmake                    # FetchContent for mtl5, universal, Catch2 (optional: reflex)
├── include/accelmpc/
│   ├── config.hpp                    # Horizon H, state N=12, input M=4, penalties rho_eq/rho_ineq
│   ├── types.hpp                     # Scalar/Accumulator aliases (float, fixpnt, posit + quire)
│   ├── banded_chol.hpp               # Offline KKT assembly & banded Cholesky extractor (MTL5 sparse -> banded)
│   ├── kernels/
│   │   ├── banded_trisolve.hpp       # Sliding-window O(h * N_var) forward/backward substitution
│   │   ├── operator_full_sparse.hpp  # FullSparsePolicy using mtl::mat::ell_matrix
│   │   └── operator_staged.hpp       # StagedPolicy using stack-allocated 12x12 A and 12x4 B
│   └── solver.hpp                    # AdmmSolver<Scalar, Accumulator, OperatorPolicy, Config>
├── tests/
│   ├── test_banded_trisolve.cpp      # Verify sliding-window solve against mtl::sparse::cholesky_solve
│   ├── test_precision_sweep.cpp      # Compare double vs float vs fixpnt<32,10> vs posit<16,1>
│   └── test_closed_loop_reflex.cpp   # Closed-loop 1 kHz hover/figure-8 with branes::reflex::QuadrotorModel
└── bench/
    └── bench_admm.cpp                # Latency per iteration across H={10..200} and backends
```

## Deployment/Test Targets

### CPU: Arduino Ventuno Q / Qualcomm Rubik Pi (ARM Cortex-A78 + Hexagon NPU)

* Compile `accelmpc-mtl` on a Ventuno Q or Rubik Pi with `-march=armv8.2-a+dotprod+fp16`

### FPGA (PYNQ-Z2 Board)

* **Resource fit:** The Zynq-7020's Artix-7 fabric has 53,200 LUTs, 106,400 FFs, 140 BRAMs (4.9 Mb), and 220 DSP48E1 slices. In the AccelMPC paper, for flight horizons ($H \le 40$), both `full_sparse` and `staged_a` use only a fraction of the Artix-7 100T and fit comfortably inside the Zynq-7020 PL on the PYNQ-Z2!
* MTL5 offline setup on the **ARM Cortex-A9 in Linux/C++ (or Python via PYNQ overlays)**, write the banded Cholesky matrices into shared memory/BRAM via AXI, and trigger the PL solver in microseconds.
* **How to bridge MTL5/Universal and Vitis HLS:**
  Vitis HLS requires static array bounds and synthesizable C++ (no `std::vector` heap allocations inside the top-level synthesized hardware function).
  If you write your inner kernels (`banded_forward_solve`, `banded_backward_solve`, and `StagedPolicy::step`) as **pure template functions operating on raw pointers / `std::span` / fixed-size C arrays** (or MTL5 `tag::on_stack` views) parameterized on `Scalar` and `Acc`:
  * **On CPU / Ventuno Q / KPU:** `Scalar` = `float`, `sw::universal::fixpnt<32,10>`, or `sw::universal::posit<16,1>`, wrapped by `AdmmSolver`'s MTL5 containers.
  * **On PYNQ-Z2 (Vitis HLS):** You instantiate those *exact same kernel templates* with `Scalar` = `ap_fixed<32,10>` (or `sw::universal::fixpnt` if using constexpr/value-only paths) and synthesize them into the Zynq-7020 bitstream
