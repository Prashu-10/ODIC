#pragma once
#include "core/status.h"
#include "runtime/op.h"

namespace aln {

// Softmax in FP32 (input logits typically FP32).
class SoftmaxOp final : public Op {
 public:
  SoftmaxOp(int in, int out) : in_(in), out_(out) {}

  const char* Type() const override { return "Softmax"; }
  Status Infer(Graph& g) override;
  Status Run(Graph& g, RunContext& ctx) override;

 private:
  int in_, out_;
};

}  // namespace aln

