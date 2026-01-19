#include <cstdint>
#include <iostream>
#include <vector>

#include "core/utils.h"
#include "kernels/dispatch.h"

#define TASSERT(cond) \
  do { \
    if (!(cond)) { \
      std::cerr << "ASSERT FAIL: " #cond " @ " << __FILE__ << ":" << __LINE__ << "\n"; \
      return 1; \
    } \
  } while (0)

int main() {
  using namespace aln;

  // 1x1 conv: N=1, C=1, H=2, W=3, OC=2, KH=1, KW=1
  // Input (NCHW):
  // [[ 1,  2,  3],
  //  [ 4,  5,  6]]
  const int N=1, C=1, H=2, W=3;
  const int OC=2, KH=1, KW=1;
  const int OH=H, OW=W;

  std::vector<int8_t> in = { 1,2,3, 4,5,6 }; // NCHW contiguous
  // weights: [OC,C,KH,KW] => for 1x1: just 2 scalars
  // oc0 weight=2, oc1 weight=-1
  std::vector<int8_t> w = { 2, -1 };
  // bias: [OC] int32
  std::vector<int32_t> b = { 1, -2 };
  std::vector<int8_t> out((size_t)N*OC*OH*OW, 0);

  // Quant params: use identity-ish so math is easy.
  // With s_in=1, s_w=1, s_out=1, zero=0 => output approx (sum + bias) clamped to int8.
  const float s_in = 1.0f; const int32_t z_in = 0;
  float w_scales[2] = {1.0f, 1.0f};
  int32_t w_zeros[2] = {0, 0};
  const float s_out = 1.0f; const int32_t z_out = 0;

  Conv2DInt8(
      in.data(), w.data(), b.data(), out.data(),
      N, C, H, W,
      OC, KH, KW,
      /*stride_h=*/1, /*stride_w=*/1,
      /*pad_t=*/0, /*pad_l=*/0, /*pad_b=*/0, /*pad_r=*/0,
      s_in, z_in,
      w_scales, w_zeros,
      s_out, z_out,
      /*fuse_relu=*/false);

  // Expected:
  // oc0: y = 2*x + 1
  // oc1: y = -1*x - 2
  // Layout out: [N,OC,H,W] contiguous => oc0 plane then oc1 plane
  std::vector<int8_t> exp_oc0 = { 3,5,7, 9,11,13 };
  std::vector<int8_t> exp_oc1 = { -3,-4,-5, -6,-7,-8 };

  for (int i = 0; i < H*W; ++i) {
    TASSERT(out[i] == exp_oc0[i]);
  }
  for (int i = 0; i < H*W; ++i) {
    TASSERT(out[H*W + i] == exp_oc1[i]);
  }

  std::cout << "PASS test_conv_int8\n";
  return 0;
}

