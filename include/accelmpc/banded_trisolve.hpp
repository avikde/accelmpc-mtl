#pragma once

// Sliding-window O(bw * n_var) banded forward and backward substitution.
// Allocation-free inner kernel operating on float32 banded Cholesky tables.

#include <mtl/mat/dense2D.hpp>

#include <cstddef>

namespace accelmpc {

// Solves L y = b where L_banded(i, bw-1-k) = L(i, i-k) and L_banded(i, bw-1) = 1 / L(i,i).
inline void banded_forward_solve(const mtl::mat::dense2D<float>& L_banded, std::size_t bw, const float* b, float* y,
                                 std::size_t n_var) {
	// Go row-wise top to bottom
	for (std::size_t i = 0; i < n_var; ++i) {
		float acc = b[i];
		// dot product with the sliding window of last few y elements
		for (std::size_t c = 0; c + 1 < bw; ++c) {
			if (i + c + 1 >= bw) acc -= L_banded(i, c) * y[i + c + 1 - bw];
		}
		// scale by the (reciprocal) diag elem in the last col
		y[i] = acc * L_banded(i, bw - 1);
	}
}

// Solves L^T x = y where LT_banded(i, k) = L(i+k, i) and LT_banded(i, 0) = 1 / L(i,i).
inline void banded_backward_solve(const mtl::mat::dense2D<float>& LT_banded, std::size_t bw, const float* y, float* x,
                                  std::size_t n_var) {
	// row-wise bottom to top
	for (std::size_t ii = n_var; ii-- > 0;) {
		float acc = y[ii];
		// dot product with sliding window of last few x elements
		for (std::size_t c = 1; c < bw && ii + c < n_var; ++c) acc -= LT_banded(ii, c) * x[ii + c];
		// scale by the (reciprocal) diag elem in the first col
		x[ii] = acc * LT_banded(ii, 0);
	}
}

// Combined solve (L L^T) x = b using scratch buffer y of length n_var.
inline void banded_cholesky_solve(const mtl::mat::dense2D<float>& L_banded, const mtl::mat::dense2D<float>& LT_banded,
                                  std::size_t bw, const float* b, float* y, float* x, std::size_t n_var) {
	banded_forward_solve(L_banded, bw, b, y, n_var);
	banded_backward_solve(LT_banded, bw, y, x, n_var);
}

} // namespace accelmpc
