#include "kernels/reference/softmax_f32_ref.h"

#include <algorithm>
#include <cmath>

namespace aln::ref {

void SoftmaxF32Ref(const float* in, float* out, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* x = in + r * cols;
    float* y = out + r * cols;

    float mx = x[0];
    for (int c = 1; c < cols; ++c) mx = std::max(mx, x[c]);

    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
      y[c] = std::exp(x[c] - mx);
      sum += y[c];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int c = 0; c < cols; ++c) y[c] *= inv;
  }
}

}  // namespace aln::ref

