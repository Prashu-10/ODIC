#pragma once
#include "core/status.h"
#include "runtime/op.h"

namespace aln {

struct MaxPool2DParams {
  int kernel_h = 2, kernel_w = 2;
  int stride_h = 2, stride_w = 2;
  int pad_t = 0, pad_l = 0, pad_b = 0, pad_r = 0;
};

class MaxPool2DOp final : public Op {
 public:
  MaxPool2DOp(int in, int out, MaxPool2DParams p) : in_(in), out_(out), p_(p) {}

  const char* Type() const override { return "MaxPool2D"; }
  Status Infer(Graph& g) override;
  Status Run(Graph& g, RunContext& ctx) override;

 private:
  int in_, out_;
  MaxPool2DParams p_;
};

}  // namespace aln

