#include "kernels/dispatch.h"

#include "kernels/reference/conv2d_int8_ref.h"
#include "kernels/reference/elemwise_int8_ref.h"
#include "kernels/reference/gemm_int8_ref.h"
#include "kernels/reference/pool_int8_ref.h"
#include "kernels/reference/softmax_f32_ref.h"

namespace aln {

KernelCaps DetectKernelCaps() {
  KernelCaps caps;
  // TODO: runtime NEON detection if desired; keep false for now.
  caps.neon = false;
  return caps;
}

void Conv2DInt8(
    const int8_t* in, const int8_t* w, const int32_t* bias, int8_t* out,
    int N, int C, int H, int W,
    int OC, int KH, int KW,
    int stride_h, int stride_w,
    int pad_t, int pad_l, int pad_b, int pad_r,
    float in_scale, int32_t in_zero,
    const float* w_scales, const int32_t* w_zeros,
    float out_scale, int32_t out_zero,
    bool fuse_relu) {
  ref::Conv2DInt8Ref(in, w, bias, out,
                     N, C, H, W, OC, KH, KW,
                     stride_h, stride_w, pad_t, pad_l, pad_b, pad_r,
                     in_scale, in_zero, w_scales, w_zeros,
                     out_scale, out_zero, fuse_relu);
}

void GemmInt8(
    const int8_t* a, const int8_t* b, const int32_t* bias, int8_t* c,
    int M, int K, int Ncol,
    float a_scale, int32_t a_zero,
    const float* b_scales, const int32_t* b_zeros,
    float out_scale, int32_t out_zero,
    bool fuse_relu) {
  ref::GemmInt8Ref(a, b, bias, c,
                   M, K, Ncol,
                   a_scale, a_zero, b_scales, b_zeros,
                   out_scale, out_zero, fuse_relu);
}

void MaxPool2DInt8(
    const int8_t* in, int8_t* out,
    int N, int C, int H, int W,
    int OH, int OW,
    int kH, int kW,
    int sH, int sW,
    int pT, int pL, int pB, int pR) {
  ref::MaxPool2DInt8Ref(in, out,
                        N, C, H, W, OH, OW,
                        kH, kW, sH, sW,
                        pT, pL, pB, pR);
}

void ReLUInplaceInt8(int8_t* data, size_t n, int32_t zero_point) {
  ref::ReLUInplaceInt8Ref(data, n, zero_point);
}

void SoftmaxF32(const float* in, float* out, int rows, int cols) {
  ref::SoftmaxF32Ref(in, out, rows, cols);
}

}  // namespace aln


