#include "ops/lrn.h"

#include "runtime/executor.h"
#include "runtime/graph.h"

namespace aln {

Status LRNOp::Infer(Graph& g) {
  Tensor& in = g.tensor(in_);
  Tensor& out = g.tensor(out_);

  // Keep same shape. For now we only support FP32 LRN later.
  out.shape = in.shape;
  out.dtype = in.dtype;
  out.q = in.q;
  out.RecomputeBytes();
  return Status::Ok();
}

Status LRNOp::Run(Graph&, RunContext&) {
  // TODO: Implement LRN (likely in FP32) or remove LRN from graph.
  return Status(StatusCode::kUnimplemented, "LRN not implemented yet");
}

}  // namespace aln

