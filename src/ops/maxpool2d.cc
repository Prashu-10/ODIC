#include "ops/maxpool2d.h"

#include "core/utils.h"
#include "kernels/dispatch.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

namespace aln {

Status MaxPool2DOp::Infer(Graph& g) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  // Expect NCHW
  if (in.shape.size() != 4) return Status(StatusCode::kInvalidArgument, "MaxPool expects 4D NCHW tensor");

  const int N = in.shape[0];
  const int C = in.shape[1];
  const int H = in.shape[2];
  const int W = in.shape[3];

  const int OH = (H + p_.pad_t + p_.pad_b - p_.kernel_h) / p_.stride_h + 1;
  const int OW = (W + p_.pad_l + p_.pad_r - p_.kernel_w) / p_.stride_w + 1;

  if (OH <= 0 || OW <= 0) return Status(StatusCode::kInvalidArgument, "MaxPool output size <=0");

  out.shape = {N, C, OH, OW};
  out.dtype = in.dtype;
  out.q = in.q;
  out.RecomputeBytes();
  return Status::Ok();
}

Status MaxPool2DOp::Run(Graph& g, RunContext& ctx) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  void* in_ptr_v = ctx.tensor_ptrs[(size_t)in_];
  void* out_ptr_v = ctx.tensor_ptrs[(size_t)out_];
  if (!in_ptr_v || !out_ptr_v) {
    return Status(StatusCode::kInternal, "MaxPool missing tensor pointers (Bind not called?)");
  }

  if (in.dtype != DType::kI8) {
    return Status(StatusCode::kUnimplemented, "MaxPool only implemented for int8");
  }
  if (in.shape.size() != 4 || out.shape.size() != 4) {
    return Status(StatusCode::kInvalidArgument, "MaxPool expects NCHW 4D tensors");
  }

  const int N = in.shape[0];
  const int C = in.shape[1];
  const int H = in.shape[2];
  const int W = in.shape[3];
  const int OH = out.shape[2];
  const int OW = out.shape[3];

  MaxPool2DInt8(
      static_cast<const int8_t*>(in_ptr_v),
      static_cast<int8_t*>(out_ptr_v),
      N, C, H, W,
      OH, OW,
      p_.kernel_h, p_.kernel_w,
      p_.stride_h, p_.stride_w,
      p_.pad_t, p_.pad_l, p_.pad_b, p_.pad_r);

  return Status::Ok();
}

}  // namespace aln

