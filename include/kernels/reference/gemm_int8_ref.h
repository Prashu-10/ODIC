#pragma once
#include <cstdint>

namespace aln::ref {

void GemmInt8Ref(
    const int8_t* a, const int8_t* b, const int32_t* bias, int8_t* c,
    int M, int K, int Ncol,
    float a_scale, int32_t a_zero,
    const float* b_scales, const int32_t* b_zeros,
    float out_scale, int32_t out_zero,
    bool fuse_relu);

}  // namespace aln::ref

