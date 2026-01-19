#include "ops/reshape.h"

#include <cstring>

#include "core/utils.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

namespace aln {

Status ReshapeOp::Infer(Graph& g) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  const size_t in_numel = Numel(in.shape);

  std::vector<int> shape = new_shape_;
  int neg1_count = 0;
  int64_t known = 1;

  for (int d : shape) {
    if (d == -1) {
      neg1_count++;
    } else {
      if (d <= 0) return Status(StatusCode::kInvalidArgument, "Reshape dim must be >0 or -1");
      known *= d;
    }
  }
  if (neg1_count > 1) return Status(StatusCode::kInvalidArgument, "Reshape supports at most one -1");

  if (neg1_count == 1) {
    if (known <= 0) return Status(StatusCode::kInvalidArgument, "Reshape invalid known product");
    if (in_numel % (size_t)known != 0) return Status(StatusCode::kInvalidArgument, "Reshape cannot infer -1");
    const int inferred = static_cast<int>(in_numel / (size_t)known);
    for (int& d : shape) if (d == -1) d = inferred;
  } else {
    if ((size_t)known != in_numel) return Status(StatusCode::kInvalidArgument, "Reshape numel mismatch");
  }

  out.shape = std::move(shape);
  out.dtype = in.dtype;
  out.q = in.q;
  out.RecomputeBytes();
  return Status::Ok();
}

Status ReshapeOp::Run(Graph& g, RunContext& ctx) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  void* in_ptr = ctx.tensor_ptrs[(size_t)in_];
  void* out_ptr = ctx.tensor_ptrs[(size_t)out_];
  if (!in_ptr || !out_ptr) {
    return Status(StatusCode::kInternal, "Reshape missing tensor pointers (Bind not called?)");
  }
  if (in.bytes != out.bytes) {
    return Status(StatusCode::kInternal, "Reshape bytes mismatch");
  }

  if (in_ptr != out_ptr) std::memcpy(out_ptr, in_ptr, out.bytes);
  return Status::Ok();
}

}  // namespace aln

