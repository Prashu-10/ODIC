#pragma once
#include "core/status.h"
#include "runtime/op.h"

namespace aln {

class ReLUOp final : public Op {
 public:
  ReLUOp(int in, int out) : in_(in), out_(out) {}

  const char* Type() const override { return "ReLU"; }
  Status Infer(Graph& g) override;
  Status Run(Graph& g, RunContext& ctx) override;

  bool SupportsInplace() const override { return true; }
  int InplaceInputIndex() const override { return 0; }

 private:
  int in_, out_;
};

}  // namespace aln

