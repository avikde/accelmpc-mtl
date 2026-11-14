# accelmpc-mtl
AccelMPC implementation with MTL

## Build and test

Pre-reqs on Linux/WSL:
```bash
sudo apt-get install g++ cmake
```

Build
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```
To build against local checkouts of MTL5 or Universal, pass `-DFETCHCONTENT_SOURCE_DIR_MTL5=/path/to/mtl5` or `-DFETCHCONTENT_SOURCE_DIR_UNIVERSAL=/path/to/universal`.

Test

- Run the test binary directly: `./build/tests/test_banded_chol`. It prints the bandwidth, residuals, and a PASS/FAIL line per check.

## References:
- [AccelMPC](https://a2r-lab.org/publication/accelmpc/)
- [AccelMPC paper](https://arxiv.org/html/2609.09380v1)
- [AccelMPC FPGA ADMM solver](https://github.com/A2R-Lab/ADMM_FPGA)
- [MTL5](https://stillwater-sc.github.io/mtl5/)
- [Branes Reflex repo](https://github.com/branes-ai/reflex)
