#pragma once
#include <cstddef>
#include <cstdint>

namespace aln {

// Compile-time toggles (later):
//   -DALN_USE_NEON=ON
//   -DALN_USE_REFERENCE=ON
struct KernelCaps {
  bool neon = false;
};

KernelCaps DetectKernelCaps();

// --- INT8 kernels (reference signatures) ---
// NCHW conv: input int8, weights int8 (O,I,KH,KW or O, I/groups, KH, KW), bias int32 (O)
// Output int8.
void Conv2DInt8(
    const int8_t* in, const int8_t* w, const int32_t* bias, int8_t* out,
    int N, int C, int H, int W,
    int OC, int KH, int KW,
    int stride_h, int stride_w,
    int pad_t, int pad_l, int pad_b, int pad_r,
    float in_scale, int32_t in_zero,
    const float* w_scales, const int32_t* w_zeros,  // per OC
    float out_scale, int32_t out_zero,
    bool fuse_relu);

void GemmInt8(
    const int8_t* a, const int8_t* b, const int32_t* bias, int8_t* c,
    int M, int K, int Ncol,
    float a_scale, int32_t a_zero,
    const float* b_scales, const int32_t* b_zeros,  // per output column
    float out_scale, int32_t out_zero,
    bool fuse_relu);

void MaxPool2DInt8(
    const int8_t* in, int8_t* out,
    int N, int C, int H, int W,
    int OH, int OW,
    int kH, int kW,
    int sH, int sW,
    int pT, int pL, int pB, int pR);

void ReLUInplaceInt8(int8_t* data, size_t n, int32_t zero_point);

// FP32 softmax for last layer.
void SoftmaxF32(const float* in, float* out, int rows, int cols);

}  // namespace aln

