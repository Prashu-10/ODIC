#include "kernels/reference/conv2d_int8_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace aln::ref {

static inline int8_t clamp_i8(int32_t v) {
  if (v < -128) return -128;
  if (v > 127) return 127;
  return static_cast<int8_t>(v);
}

void Conv2DInt8Ref(
    const int8_t* in, const int8_t* w, const int32_t* bias, int8_t* out,
    int N, int C, int H, int W,
    int OC, int KH, int KW,
    int stride_h, int stride_w,
    int pad_t, int pad_l, int pad_b, int pad_r,
    float in_scale, int32_t in_zero,
    const float* w_scales, const int32_t* w_zeros,
    float out_scale, int32_t out_zero,
    bool fuse_relu) {
  // Assumptions (for this reference kernel):
  // - Layout: NCHW
  // - Weight layout: [OC, C, KH, KW] contiguous
  // - dilation=1, groups=1 (handled at Op-level later if needed)

  const int OH = (H + pad_t + pad_b - KH) / stride_h + 1;
  const int OW = (W + pad_l + pad_r - KW) / stride_w + 1;

  for (int n = 0; n < N; ++n) {
    for (int oc = 0; oc < OC; ++oc) {
      const float w_scale = w_scales ? w_scales[oc] : 1.0f;
      const int32_t w_zero = w_zeros ? w_zeros[oc] : 0;

      // multiplier maps int32(acc) -> int8 domain
      const float multiplier = (in_scale * w_scale) / out_scale;

      for (int oh = 0; oh < OH; ++oh) {
        const int ih0 = oh * stride_h - pad_t;
        for (int ow = 0; ow < OW; ++ow) {
          const int iw0 = ow * stride_w - pad_l;

          int32_t acc = bias ? bias[oc] : 0;

          for (int c = 0; c < C; ++c) {
            for (int kh = 0; kh < KH; ++kh) {
              const int ih = ih0 + kh;
              if (ih < 0 || ih >= H) continue;

              for (int kw = 0; kw < KW; ++kw) {
                const int iw = iw0 + kw;
                if (iw < 0 || iw >= W) continue;

                const int in_idx = ((n * C + c) * H + ih) * W + iw;
                const int w_idx  = (((oc * C + c) * KH + kh) * KW + kw);

                const int32_t a = static_cast<int32_t>(in[in_idx]) - in_zero;
                const int32_t b = static_cast<int32_t>(w[w_idx]) - w_zero;
                acc += a * b;
              }
            }
          }

          // Requantize
          float yf = static_cast<float>(acc) * multiplier + static_cast<float>(out_zero);
          int32_t yi = static_cast<int32_t>(yf >= 0.0f ? (yf + 0.5f) : (yf - 0.5f));

          if (fuse_relu) yi = std::max<int32_t>(yi, out_zero);
          out[((n * OC + oc) * OH + oh) * OW + ow] = clamp_i8(yi);
        }
      }
    }
  }
}

}  // namespace aln::ref

