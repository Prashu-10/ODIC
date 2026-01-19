#pragma once
#include "core/status.h"
#include "runtime/op.h"

namespace aln {

// Local Response Normalization (AlexNet-style). Usually run in FP32.
// If you want fully int8, you’ll need an approximation; keep FP32 initially.
struct LRNParams {
  int local_size = 5;
  float alpha = 1e-4f;
  float beta = 0.75f;
  float k = 2.0f;
};

class LRNOp final : public Op {
 public:
  LRNOp(int in, int out, LRNParams p) : in_(in), out_(out), p_(p) {}

  const char* Type() const override { return "LRN"; }
  Status Infer(Graph& g) override;
  Status Run(Graph& g, RunContext& ctx) override;

 private:
  int in_, out_;
  LRNParams p_;
};

}  // namespace aln

