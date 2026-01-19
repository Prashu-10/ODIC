#include "ops/softmax.h"

#include <vector>

#include "core/utils.h"
#include "kernels/dispatch.h"
#include "runtime/executor.h"
#include "runtime/graph.h"

namespace aln {

// thread-local fallback temp (used only when ctx.scratch is not enough)
static thread_local std::vector<float> g_softmax_tmp;

Status SoftmaxOp::Infer(Graph& g) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  out.shape = in.shape;
  out.dtype = DType::kF32;
  out.q = {};
  out.RecomputeBytes();
  return Status::Ok();
}

Status SoftmaxOp::Run(Graph& g, RunContext& ctx) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  void* in_ptr_v  = ctx.tensor_ptrs[(size_t)in_];
  void* out_ptr_v = ctx.tensor_ptrs[(size_t)out_];
  if (!in_ptr_v || !out_ptr_v) {
    return Status(StatusCode::kInternal, "Softmax missing tensor pointers (Bind not called?)");
  }

  if (in.shape.empty()) return Status(StatusCode::kInvalidArgument, "Softmax input shape empty");
  const int cols = in.shape.back();
  if (cols <= 0) return Status(StatusCode::kInvalidArgument, "Softmax cols <= 0");

  const size_t total = Numel(in.shape);
  if (total % (size_t)cols != 0) return Status(StatusCode::kInternal, "Softmax numel%cols != 0");
  const int rows = static_cast<int>(total / (size_t)cols);

  float* out_f = static_cast<float*>(out_ptr_v);

  if (in.dtype == DType::kF32) {
    SoftmaxF32(static_cast<const float*>(in_ptr_v), out_f, rows, cols);
    return Status::Ok();
  }

  if (in.dtype == DType::kI8) {
    const int8_t* in_i8 = static_cast<const int8_t*>(in_ptr_v);
    const size_t need_bytes = total * sizeof(float);

    float* tmp = nullptr;
    if (ctx.scratch && ctx.scratch_bytes >= need_bytes) {
      tmp = reinterpret_cast<float*>(ctx.scratch);
    } else {
      g_softmax_tmp.resize(total);
      tmp = g_softmax_tmp.data();
    }

    const float s = in.q.scale;
    const int32_t z = in.q.zero;
    for (size_t i = 0; i < total; ++i) {
      tmp[i] = (static_cast<int32_t>(in_i8[i]) - z) * s;
    }

    SoftmaxF32(tmp, out_f, rows, cols);
    return Status::Ok();
  }

  return Status(StatusCode::kUnimplemented, "Softmax supports input FP32 or INT8 only");
}

}  // namespace aln

