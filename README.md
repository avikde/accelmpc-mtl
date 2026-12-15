# accelmpc-mtl
Minimal [AccelMPC](https://arxiv.org/html/2609.09380v2) implementation with [MTL5](https://stillwater-sc.github.io/mtl5/) using `float32` arithmetic and the full sparse operator mapping.

## Architecture

```text
accelmpc-mtl/
├── CMakeLists.txt                # Project definition and MTL5 FetchContent
├── include/accelmpc/
│   ├── config.hpp                # Horizon H, state N=12, input M=4, derived sizes
│   ├── banded_chol.hpp           # Offline KKT assembly & float32 banded Cholesky extractor
│   ├── banded_trisolve.hpp       # Sliding-window O(bw * n_var) forward/backward substitution
│   └── solver.hpp                # Allocation-free float32 sparse AdmmSolver<Config>
└── tests/
    ├── CMakeLists.txt
    ├── test_banded_chol.cpp      # Verify KKT assembly, banded L/L^T extraction, and banded solve
    └── test_solver.cpp           # Verify end-to-end ADMM convergence and control bounds
```

## Build and test

Pre-reqs on Linux/WSL:
```bash
sudo apt-get install g++ cmake
```

Build:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```
To build against a local checkout of MTL5, pass `-DFETCHCONTENT_SOURCE_DIR_MTL5=/path/to/mtl5`.

Test:
```sh
ctest --test-dir build --output-on-failure
```
Or run the test binaries directly:
- `./build/tests/test_banded_chol` — verifies KKT assembly, banded Cholesky extraction, and sliding-window banded substitution.
- `./build/tests/test_solver` — verifies end-to-end ADMM convergence and constraint satisfaction.

## Future Steps
- **Precision optimization:** Integrate Stillwater Universal (`fixpnt`, `posit`, `cfloat`, `quire`) and Vitis HLS `ap_fixed` to sweep reduced-precision representations and find the minimum bit-width that maintains closed-loop flight stability.
- **Staged operator mapping:** Add the AccelMPC `staged` $(A, B)$ operator implementation alongside the full sparse matrix version to reduce memory footprint for resource-constrained FPGA targets.

## References
- [AccelMPC](https://a2r-lab.org/publication/accelmpc/)
- [AccelMPC paper](https://arxiv.org/html/2609.09380v2)
- [AccelMPC FPGA ADMM solver](https://github.com/A2R-Lab/ADMM_FPGA)
- [MTL5](https://stillwater-sc.github.io/mtl5/)
- [Branes Reflex repo](https://github.com/branes-ai/reflex)
