#pragma once
#include <vector>
#include "core/status.h"
#include "runtime/op.h"

namespace aln {

class ReshapeOp final : public Op {
 public:
  ReshapeOp(int in, int out, std::vector<int> new_shape)
      : in_(in), out_(out), new_shape_(std::move(new_shape)) {}

  const char* Type() const override { return "Reshape"; }
  Status Infer(Graph& g) override;
  Status Run(Graph& g, RunContext& ctx) override;

  bool SupportsInplace() const override { return true; }
  int InplaceInputIndex() const override { return 0; }

 private:
  int in_, out_;
  std::vector<int> new_shape_;
};

}  // namespace aln

