#include "kernels/reference/gemm_int8_ref.h"

#include <algorithm>
#include <cstdint>

namespace aln::ref {

static inline int8_t clamp_i8(int32_t v) {
  if (v < -128) return -128;
  if (v > 127) return 127;
  return static_cast<int8_t>(v);
}

void GemmInt8Ref(
    const int8_t* a, const int8_t* b, const int32_t* bias, int8_t* c,
    int M, int K, int Ncol,
    float a_scale, int32_t a_zero,
    const float* b_scales, const int32_t* b_zeros,
    float out_scale, int32_t out_zero,
    bool fuse_relu) {
  // Assumptions:
  // - A is [M, K] row-major
  // - B is [Ncol, K] row-major (each output column/neuron has K weights)
  // - C is [M, Ncol] row-major

  for (int m = 0; m < M; ++m) {
    for (int j = 0; j < Ncol; ++j) {
      const float w_scale = b_scales ? b_scales[j] : 1.0f;
      const int32_t w_zero = b_zeros ? b_zeros[j] : 0;
      const float multiplier = (a_scale * w_scale) / out_scale;

      int32_t acc = bias ? bias[j] : 0;

      const int a_row = m * K;
      const int b_row = j * K;
      for (int k = 0; k < K; ++k) {
        const int32_t av = static_cast<int32_t>(a[a_row + k]) - a_zero;
        const int32_t bv = static_cast<int32_t>(b[b_row + k]) - w_zero;
        acc += av * bv;
      }

      float yf = static_cast<float>(acc) * multiplier + static_cast<float>(out_zero);
      int32_t yi = static_cast<int32_t>(yf >= 0.0f ? (yf + 0.5f) : (yf - 0.5f));
      if (fuse_relu) yi = std::max<int32_t>(yi, out_zero);

      c[m * Ncol + j] = clamp_i8(yi);
    }
  }
}

}  // namespace aln::ref

