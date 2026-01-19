#include "kernels/reference/pool_int8_ref.h"

#include <cstdint>

namespace aln::ref {

void MaxPool2DInt8Ref(
    const int8_t* in, int8_t* out,
    int N, int C, int H, int W,
    int OH, int OW,
    int kH, int kW,
    int sH, int sW,
    int pT, int pL, int pB, int pR) {
  // NCHW
  (void)pB; (void)pR; // computed via OH/OW and bounds checks

  for (int n = 0; n < N; ++n) {
    for (int c = 0; c < C; ++c) {
      for (int oh = 0; oh < OH; ++oh) {
        const int ih0 = oh * sH - pT;
        for (int ow = 0; ow < OW; ++ow) {
          const int iw0 = ow * sW - pL;

          int8_t best = static_cast<int8_t>(-128);

          for (int kh = 0; kh < kH; ++kh) {
            const int ih = ih0 + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < kW; ++kw) {
              const int iw = iw0 + kw;
              if (iw < 0 || iw >= W) continue;

              const int idx = ((n * C + c) * H + ih) * W + iw;
              const int8_t v = in[idx];
              if (v > best) best = v;
            }
          }

          out[((n * C + c) * OH + oh) * OW + ow] = best;
        }
      }
    }
  }
}

}  // namespace aln::ref

