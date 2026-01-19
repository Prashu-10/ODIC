#include "ops/relu.h"

#include <cstring>

#include "core/utils.h"
#include "kernels/dispatch.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

namespace aln {

Status ReLUOp::Infer(Graph& g) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  out.shape = in.shape;
  out.dtype = in.dtype;
  out.q = in.q;
  out.RecomputeBytes();
  return Status::Ok();
}

Status ReLUOp::Run(Graph& g, RunContext& ctx) {
  Tensor& in = g.tensor(in_);
  (void)in;
  Tensor& out = g.tensor(out_);

  void* in_ptr_v = ctx.tensor_ptrs[(size_t)in_];
  void* out_ptr_v = ctx.tensor_ptrs[(size_t)out_];

  if (!in_ptr_v || !out_ptr_v) {
    return Status(StatusCode::kInternal, "ReLU missing tensor pointers (Bind not called?)");
  }
  if (g.tensor(in_).dtype != DType::kI8) {
    return Status(StatusCode::kUnimplemented, "ReLU only implemented for int8");
  }

  int8_t* in_ptr = static_cast<int8_t*>(in_ptr_v);
  int8_t* out_ptr = static_cast<int8_t*>(out_ptr_v);

  const size_t n = Numel(g.tensor(in_).shape);

  if (out_ptr != in_ptr) std::memcpy(out_ptr, in_ptr, n);
  ReLUInplaceInt8(out_ptr, n, g.tensor(in_).q.zero);

  // ensure output quant matches input quant
  out.q = g.tensor(in_).q;
  return Status::Ok();
}

}  // namespace aln

