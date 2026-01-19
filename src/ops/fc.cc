#include "ops/fc.h"

#include <cstdint>
#include <vector>

#include "core/utils.h"
#include "kernels/dispatch.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

namespace aln {

FullyConnectedOp::FullyConnectedOp(int in, int w, int b, int out, FCParams p)
    : in_(in), w_(w), b_(b), out_(out), p_(p) {}

Status FullyConnectedOp::Infer(Graph& g) {
  Tensor& in = g.tensor(in_);
  Tensor& w  = g.tensor(w_);
  Tensor& b  = g.tensor(b_);
  Tensor& out = g.tensor(out_);

  // Input: [M,K] or [K] (treated as M=1)
  if (!(in.shape.size() == 1 || in.shape.size() == 2)) {
    return Status(StatusCode::kInvalidArgument, "FC expects input shape [K] or [M,K]");
  }
  // Weights: [Ncol,K] (row-major per output neuron)
  if (w.shape.size() != 2) return Status(StatusCode::kInvalidArgument, "FC expects weights shape [N,K]");
  if (b.shape.size() != 1) return Status(StatusCode::kInvalidArgument, "FC expects bias shape [N]");

  const int K = (in.shape.size() == 2) ? in.shape[1] : in.shape[0];
  const int M = (in.shape.size() == 2) ? in.shape[0] : 1;

  const int Ncol = w.shape[0];
  const int WK   = w.shape[1];

  if (WK != K) return Status(StatusCode::kInvalidArgument, "FC weights K != input K");
  if (b.shape[0] != Ncol) return Status(StatusCode::kInvalidArgument, "FC bias dim != N");

  out.shape = {M, Ncol};
  out.dtype = DType::kI8;
  out.q.scale = p_.out_scale;
  out.q.zero  = p_.out_zero;
  out.RecomputeBytes();
  return Status::Ok();
}

Status FullyConnectedOp::Run(Graph& g, RunContext& ctx) {
  Tensor& in  = g.tensor(in_);
  Tensor& w   = g.tensor(w_);
  Tensor& b   = g.tensor(b_);
  Tensor& out = g.tensor(out_);

  void* in_ptr_v  = ctx.tensor_ptrs[(size_t)in_];
  void* w_ptr_v   = ctx.tensor_ptrs[(size_t)w_];
  void* b_ptr_v   = ctx.tensor_ptrs[(size_t)b_];
  void* out_ptr_v = ctx.tensor_ptrs[(size_t)out_];

  if (!in_ptr_v || !out_ptr_v) {
    return Status(StatusCode::kInternal, "FC missing activation pointers (Bind not called?)");
  }
  if (!w_ptr_v || !b_ptr_v) {
    return Status(StatusCode::kInternal,
                  "FC missing weight/bias pointers. "
                  "Bind weight tensors into RunContext.tensor_ptrs[w_id/b_id] manually or add WeightStore to RunContext.");
  }

  if (in.dtype != DType::kI8 || w.dtype != DType::kI8 || b.dtype != DType::kI32 || out.dtype != DType::kI8) {
    return Status(StatusCode::kInvalidArgument, "FC expects in/w/out int8 and bias int32");
  }

  const int K = (in.shape.size() == 2) ? in.shape[1] : in.shape[0];
  const int M = (in.shape.size() == 2) ? in.shape[0] : 1;

  const int Ncol = w.shape[0];

  // Weight quant bring-up: replicate per-tensor quant across outputs.
  static thread_local std::vector<float> b_scales;
  static thread_local std::vector<int32_t> b_zeros;
  b_scales.assign((size_t)Ncol, w.q.scale);
  b_zeros.assign((size_t)Ncol, w.q.zero);

  GemmInt8(
      static_cast<const int8_t*>(in_ptr_v),
      static_cast<const int8_t*>(w_ptr_v),
      static_cast<const int32_t*>(b_ptr_v),
      static_cast<int8_t*>(out_ptr_v),
      M, K, Ncol,
      in.q.scale, in.q.zero,
      b_scales.data(), b_zeros.data(),
      out.q.scale, out.q.zero,
      p_.fuse_relu);

  return Status::Ok();
}

}  // namespace aln

