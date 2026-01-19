#include "ops/conv2d.h"

#include <cstdint>
#include <vector>

#include "core/utils.h"
#include "kernels/dispatch.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

namespace aln {

Conv2DOp::Conv2DOp(int in, int w, int b, int out, Conv2DParams p)
    : in_(in), w_(w), b_(b), out_(out), p_(p) {}

Status Conv2DOp::Infer(Graph& g) {
  Tensor& in = g.tensor(in_);
  Tensor& w  = g.tensor(w_);
  Tensor& b  = g.tensor(b_);
  Tensor& out = g.tensor(out_);

  // Expect NCHW input: [N,C,H,W]
  if (in.shape.size() != 4) return Status(StatusCode::kInvalidArgument, "Conv2D expects 4D NCHW input");
  // Expect weights: [OC,C,KH,KW]
  if (w.shape.size() != 4) return Status(StatusCode::kInvalidArgument, "Conv2D expects 4D weights [OC,C,KH,KW]");
  if (b.shape.size() != 1) return Status(StatusCode::kInvalidArgument, "Conv2D expects 1D bias [OC]");

  const int N  = in.shape[0];
  const int C  = in.shape[1];
  const int H  = in.shape[2];
  const int W  = in.shape[3];

  const int OC = w.shape[0];
  const int WC = w.shape[1];
  const int KH = w.shape[2];
  const int KW = w.shape[3];

  if (WC != C) return Status(StatusCode::kInvalidArgument, "Conv2D weight C != input C");
  if (b.shape[0] != OC) return Status(StatusCode::kInvalidArgument, "Conv2D bias dim != OC");

  if (p_.dilation_h != 1 || p_.dilation_w != 1) {
    return Status(StatusCode::kUnimplemented, "Conv2D dilation!=1 not implemented in reference op");
  }
  if (p_.groups != 1) {
    return Status(StatusCode::kUnimplemented, "Conv2D groups!=1 not implemented in reference op");
  }

  const int OH = (H + p_.pad_t + p_.pad_b - KH) / p_.stride_h + 1;
  const int OW = (W + p_.pad_l + p_.pad_r - KW) / p_.stride_w + 1;
  if (OH <= 0 || OW <= 0) return Status(StatusCode::kInvalidArgument, "Conv2D output size <= 0");

  out.shape = {N, OC, OH, OW};
  out.dtype = DType::kI8;
  out.q.scale = p_.out_scale;
  out.q.zero  = p_.out_zero;
  out.RecomputeBytes();
  return Status::Ok();
}

Status Conv2DOp::Run(Graph& g, RunContext& ctx) {
  Tensor& in  = g.tensor(in_);
  Tensor& w   = g.tensor(w_);
  Tensor& b   = g.tensor(b_);
  Tensor& out = g.tensor(out_);

  void* in_ptr_v  = ctx.tensor_ptrs[(size_t)in_];
  void* w_ptr_v   = ctx.tensor_ptrs[(size_t)w_];
  void* b_ptr_v   = ctx.tensor_ptrs[(size_t)b_];
  void* out_ptr_v = ctx.tensor_ptrs[(size_t)out_];

  if (!in_ptr_v || !out_ptr_v) {
    return Status(StatusCode::kInternal, "Conv2D missing activation pointers (Bind not called?)");
  }
  if (!w_ptr_v || !b_ptr_v) {
    return Status(StatusCode::kInternal,
                  "Conv2D missing weight/bias pointers. "
                  "Bind weight tensors into RunContext.tensor_ptrs[w_id/b_id] manually or add WeightStore to RunContext.");
  }

  if (in.dtype != DType::kI8 || w.dtype != DType::kI8 || b.dtype != DType::kI32 || out.dtype != DType::kI8) {
    return Status(StatusCode::kInvalidArgument, "Conv2D expects in/w/out int8 and bias int32");
  }
  if (in.shape.size() != 4 || w.shape.size() != 4 || out.shape.size() != 4) {
    return Status(StatusCode::kInvalidArgument, "Conv2D expects NCHW tensors and [OC,C,KH,KW] weights");
  }

  const int N  = in.shape[0];
  const int C  = in.shape[1];
  const int H  = in.shape[2];
  const int W  = in.shape[3];

  const int OC = w.shape[0];
  const int KH = w.shape[2];
  const int KW = w.shape[3];

  const int OH = out.shape[2];
  const int OW = out.shape[3];

  if (p_.dilation_h != 1 || p_.dilation_w != 1) {
    return Status(StatusCode::kUnimplemented, "Conv2D dilation!=1 not implemented");
  }
  if (p_.groups != 1) {
    return Status(StatusCode::kUnimplemented, "Conv2D groups!=1 not implemented");
  }

  // Weight quant: if you don't have per-channel scales yet, replicate per-tensor quant across OC.
  // (This is a bring-up default; replace later with real per-channel scales from WeightStore/scales.bin.)
  static thread_local std::vector<float> w_scales;
  static thread_local std::vector<int32_t> w_zeros;
  w_scales.assign((size_t)OC, w.q.scale);
  w_zeros.assign((size_t)OC, w.q.zero);

  Conv2DInt8(
      static_cast<const int8_t*>(in_ptr_v),
      static_cast<const int8_t*>(w_ptr_v),
      static_cast<const int32_t*>(b_ptr_v),
      static_cast<int8_t*>(out_ptr_v),
      N, C, H, W,
      OC, KH, KW,
      p_.stride_h, p_.stride_w,
      p_.pad_t, p_.pad_l, p_.pad_b, p_.pad_r,
      in.q.scale, in.q.zero,
      w_scales.data(), w_zeros.data(),
      out.q.scale, out.q.zero,
      p_.fuse_relu);

  return Status::Ok();
}

}  // namespace aln

