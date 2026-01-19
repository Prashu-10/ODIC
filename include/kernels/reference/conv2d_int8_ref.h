#pragma once
#include <cstdint>

namespace aln::ref {

void Conv2DInt8Ref(
    const int8_t* in, const int8_t* w, const int32_t* bias, int8_t* out,
    int N, int C, int H, int W,
    int OC, int KH, int KW,
    int stride_h, int stride_w,
    int pad_t, int pad_l, int pad_b, int pad_r,
    float in_scale, int32_t in_zero,
    const float* w_scales, const int32_t* w_zeros,
    float out_scale, int32_t out_zero,
    bool fuse_relu);

}  // namespace aln::ref

